import asyncio
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
ANCHOR_DIR = ROOT_DIR / "anchors"

BASE_VOICES = {
    "South Asian English — Natural Match (Prabhat)": "en-IN-PrabhatNeural",
    "Pakistani English — Male (Asad)": "en-PK-AsadNeural",
    "US English — Male (Guy)": "en-US-GuyNeural",
    "UK English — Male (Ryan)": "en-GB-RyanNeural",
    "Pakistani Urdu — Male (Asad)": "ur-PK-AsadNeural",
}

_HANN_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def spectrogram_torch_diff(
    y: torch.Tensor,
    n_fft: int,
    hop_size: int,
    win_size: int,
) -> torch.Tensor:
    """PyTorch 2.x differentiable magnitude spectrogram matching OpenVoice bit-for-bit."""
    key = (win_size, str(y.device), y.dtype)
    if key not in _HANN_CACHE:
        _HANN_CACHE[key] = torch.hann_window(win_size, device=y.device, dtype=y.dtype)

    pad = int((n_fft - hop_size) / 2)
    y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(
        y_pad,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=_HANN_CACHE[key],
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)


def load_wav_mono(path: str | Path, target_sr: int, trim_silence: bool = False) -> torch.Tensor:
    """Load any audio file -> [1, T] float32. Optional gentle leading/trailing silence trim."""
    path = Path(path)
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        wav = torch.from_numpy(audio).float().unsqueeze(0)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
    except Exception:
        tmp_wav = path.with_suffix(".tmp_22k.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-ac", "1", "-ar", str(target_sr), str(tmp_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        audio, _ = sf.read(str(tmp_wav), dtype="float32")
        tmp_wav.unlink(missing_ok=True)
        wav = torch.from_numpy(audio).float().unsqueeze(0)

    if trim_silence and wav.shape[-1] > target_sr:
        arr = wav.squeeze(0).numpy()
        _, idx = librosa.effects.trim(arr, top_db=27)
        pad = int(0.08 * target_sr)  # keep natural 80ms breath margin
        s = max(0, int(idx[0]) - pad)
        e = min(len(arr), int(idx[1]) + pad)
        if e - s >= int(0.8 * target_sr):
            wav = wav[:, s:e]

    peak = wav.abs().max().item()
    if peak > 0.95:
        wav = wav * (0.95 / peak)
    elif trim_silence and 0.02 < peak < 0.55:
        # Boost quiet laptop microphone recordings cleanly
        wav = wav * (0.85 / peak)
    return wav


def save_wav_pcm16(path: str | Path, wav: torch.Tensor, sr: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = wav.detach().cpu().squeeze().clamp(-1.0, 1.0).numpy()
    sf.write(str(path), arr, sr, subtype="PCM_16")


def estimate_median_f0(wav_path: str | Path, sr: int = 22050) -> Optional[float]:
    """Estimate speaker median voiced fundamental pitch F0 (Hz) for natural pitch matching."""
    y = load_wav_mono(wav_path, sr, trim_silence=True).squeeze(0).numpy()
    if len(y) < sr // 2:
        return None
    f0 = librosa.yin(y, fmin=65, fmax=310, sr=sr)
    rms = librosa.feature.rms(y=y)[0]
    n = min(len(f0), len(rms))
    voiced = f0[:n][rms[:n] > np.percentile(rms[:n], 45)]
    voiced = voiced[np.isfinite(voiced) & (voiced > 68) & (voiced < 300)]
    if len(voiced) < 4:
        return None
    return float(np.median(voiced))


def align_base_pitch_to_ref(
    base_wav_path: str | Path,
    ref_wav_path: str | Path,
    out_wav_path: str | Path,
    sr: int = 22050,
) -> Path:
    """Shift base TTS fundamental pitch (within +-3.5 semitones) to match reference speaker register."""
    out_wav_path = Path(out_wav_path)
    f0_base = estimate_median_f0(base_wav_path, sr=sr)
    f0_ref = estimate_median_f0(ref_wav_path, sr=sr)
    y_base = load_wav_mono(base_wav_path, sr).squeeze(0).numpy()
    if f0_base and f0_ref and f0_base > 0 and f0_ref > 0:
        n_steps = float(np.clip(12.0 * np.log2(f0_ref / f0_base), -3.5, 3.5))
        if abs(n_steps) >= 0.25:
            y_base = librosa.effects.pitch_shift(y=y_base, sr=sr, n_steps=n_steps)
    save_wav_pcm16(out_wav_path, torch.from_numpy(y_base).unsqueeze(0), sr)
    return out_wav_path


class OpenVoiceV2Model:
    """Differentiable OpenVoice V2 with Voiced-Window Multi-Segment Reference Pooling."""

    def __init__(self, device: str = "cpu"):
        from openvoice import utils as ov_utils
        from openvoice.models import SynthesizerTrn

        self.device = device
        ov_dir = CKPT_DIR / "openvoice_v2"
        ov_dir.mkdir(parents=True, exist_ok=True)

        cfg_path = hf_hub_download(
            repo_id="myshell-ai/OpenVoiceV2",
            filename="converter/config.json",
            local_dir=str(ov_dir),
        )
        ckpt_path = hf_hub_download(
            repo_id="myshell-ai/OpenVoiceV2",
            filename="converter/checkpoint.pth",
            local_dir=str(ov_dir),
        )

        self.hps = ov_utils.get_hparams_from_file(cfg_path)
        self.sr = int(self.hps.data.sampling_rate)
        self.model = SynthesizerTrn(
            len(getattr(self.hps, "symbols", [])),
            self.hps.data.filter_length // 2 + 1,
            n_speakers=self.hps.data.n_speakers,
            **self.hps.model,
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.model.load_state_dict(ckpt["model"], strict=False)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _voiced_pooled_raw_se(self, wav_22k: torch.Tensor) -> torch.Tensor:
        """
        Differentiable multi-window voiced-segment pooling (mirrors official OpenVoice se_extractor):
        Splits audio > 2.2s into overlapping 2.0s windows and weights each chunk's GRU embedding
        by speech RMS energy so trailing mic silence never dilutes the speaker's vocal timbre.
        Returns raw unnormalized SE [1, 256].
        """
        win = int(self.sr * 2.0)
        hop = int(self.sr * 1.35)
        if wav_22k.shape[-1] <= int(self.sr * 2.2):
            chunks = wav_22k
            weights = torch.ones((chunks.shape[0], 1), device=wav_22k.device)
        else:
            chunks = wav_22k.unfold(-1, win, hop).squeeze(0)  # [N_chunks, win]
            rms = chunks.pow(2).mean(dim=-1).add(1e-12).sqrt()
            weights = torch.softmax(rms / (rms.max() * 0.22 + 1e-8), dim=0).unsqueeze(-1)

        specs = spectrogram_torch_diff(
            chunks,
            self.hps.data.filter_length,
            self.hps.data.hop_length,
            self.hps.data.win_length,
        )
        embs = self.model.ref_enc(specs.transpose(1, 2))  # [N_chunks, 256]
        return (embs * weights).sum(dim=0, keepdim=True)  # [1, 256]

    def embed_diff(self, wav_22k: torch.Tensor) -> torch.Tensor:
        """Differentiable L2-normalized speaker tone-color embedding [1, 256]."""
        return F.normalize(self._voiced_pooled_raw_se(wav_22k), p=2, dim=-1)

    @torch.no_grad()
    def extract_raw_se(self, wav_path: str | Path) -> torch.Tensor:
        """Exact raw tone embedding [1, 256, 1] for ToneColorConverter."""
        wav = load_wav_mono(wav_path, self.sr, trim_silence=False).to(self.device)
        return self._voiced_pooled_raw_se(wav).unsqueeze(-1)

    @torch.no_grad()
    def embed_file(self, wav_path: str | Path) -> torch.Tensor:
        se = self.extract_raw_se(wav_path).squeeze(-1)
        return F.normalize(se, p=2, dim=-1)

    @torch.no_grad()
    def convert(
        self,
        src_wav_path: str | Path,
        src_se: torch.Tensor,
        tgt_se: torch.Tensor,
        out_path: str | Path,
        tau: float = 0.12,
    ) -> Path:
        wav = load_wav_mono(src_wav_path, self.sr).to(self.device)
        spec = spectrogram_torch_diff(
            wav,
            self.hps.data.filter_length,
            self.hps.data.hop_length,
            self.hps.data.win_length,
        )
        spec_lengths = torch.LongTensor([spec.size(-1)]).to(self.device)
        out = self.model.voice_conversion(
            spec, spec_lengths, sid_src=src_se.to(self.device), sid_tgt=tgt_se.to(self.device), tau=tau
        )[0][0, 0]
        save_wav_pcm16(out_path, out, self.sr)
        return Path(out_path)


class ECAPAModel:
    """Differentiable SpeechBrain ECAPA-TDNN speaker verifier (Windows LocalStrategy.COPY)."""

    def __init__(self, device: str = "cpu"):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.device = device
        self.sr = 16000
        save_dir = CKPT_DIR / "ecapa"
        save_dir.mkdir(parents=True, exist_ok=True)
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(save_dir),
            run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )
        self.classifier.eval()
        for p in self.classifier.parameters():
            p.requires_grad_(False)

    def embed_diff(self, wav_16k: torch.Tensor) -> torch.Tensor:
        wav_lens = torch.ones(wav_16k.shape[0], device=wav_16k.device)
        feats = self.classifier.mods.compute_features(wav_16k)
        feats = self.classifier.mods.mean_var_norm(feats, wav_lens)
        emb = self.classifier.mods.embedding_model(feats, wav_lens)
        if emb.ndim == 3:
            emb = emb.squeeze(1)
        return F.normalize(emb, p=2, dim=-1)

    @torch.no_grad()
    def embed_file(self, wav_path: str | Path) -> torch.Tensor:
        wav = load_wav_mono(wav_path, self.sr).to(self.device)
        return self.embed_diff(wav)


class BlindWavLMReferee:
    """100% Held-Out 3rd-Party Transformer Biometric Verifier (microsoft/wavlm-base-plus-sv)."""

    def __init__(self, device: str = "cpu"):
        from transformers import WavLMForXVector

        self.device = device
        self.sr = 16000
        self.model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def embed_diff(self, wav_16k: torch.Tensor) -> torch.Tensor:
        mean = wav_16k.mean(dim=-1, keepdim=True)
        var = wav_16k.var(dim=-1, keepdim=True, unbiased=False)
        normed = (wav_16k - mean) / torch.sqrt(var + 1e-7)
        emb = self.model(input_values=normed).embeddings
        return F.normalize(emb, p=2, dim=-1)

    @torch.no_grad()
    def embed_file(self, wav_path: str | Path) -> torch.Tensor:
        wav = load_wav_mono(wav_path, self.sr).to(self.device)
        return self.embed_diff(wav)


async def _synth_edge_tts(text: str, voice: str, out_mp3: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text, voice)
    await comm.save(str(out_mp3))


def synthesize_tts_wav(
    text: str,
    out_wav: str | Path,
    voice: str = "en-IN-PrabhatNeural",
    sr: int = 22050,
) -> Path:
    """Synthesize clean speech via edge-tts (with retry) + thread-safe Windows System.Speech fallback."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_wav.with_suffix(".mp3")

    for _attempt in range(2):
        try:
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(lambda: asyncio.run(_synth_edge_tts(text, voice, tmp_mp3))).result(timeout=20)
            if tmp_mp3.exists() and tmp_mp3.stat().st_size > 200:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ac", "1", "-ar", str(sr), str(out_wav)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                tmp_mp3.unlink(missing_ok=True)
                return out_wav
        except Exception:
            tmp_mp3.unlink(missing_ok=True)

    raw_wav = out_wav.with_suffix(".sapi.wav")
    safe_text = text.replace("'", " ").replace('"', " ")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{raw_wav}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_wav), "-ac", "1", "-ar", str(sr), str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_wav.unlink(missing_ok=True)
    return out_wav


ANCHOR_SPECS = [
    ("male_deep", "en-US-ChristopherNeural", "Security systems must protect human identity from unauthorized voice cloning."),
    ("male_british", "en-GB-RyanNeural", "Adversarial audio signals hide beneath vocal harmonics without changing speech clarity."),
    ("female_bright", "en-US-JennyNeural", "Artificial intelligence voice synthesis requires only a few seconds of clean audio."),
    ("female_aus", "en-AU-NatashaNeural", "Proactive acoustic immunization stops biometric theft before recordings leave your device."),
]


class ModelHub:
    """Lazy-loaded singleton hub for all VoiceShield models and decoy anchors."""

    _instance: Optional["ModelHub"] = None

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._openvoice: Optional[OpenVoiceV2Model] = None
        self._ecapa: Optional[ECAPAModel] = None
        self._wavlm: Optional[BlindWavLMReferee] = None
        self._anchor_embs: Optional[List[Dict]] = None

    @classmethod
    def get(cls) -> "ModelHub":
        if cls._instance is None:
            cls._instance = cls(device="cpu")
        return cls._instance

    @property
    def openvoice(self) -> OpenVoiceV2Model:
        if self._openvoice is None:
            self._openvoice = OpenVoiceV2Model(self.device)
        return self._openvoice

    @property
    def ecapa(self) -> ECAPAModel:
        if self._ecapa is None:
            self._ecapa = ECAPAModel(self.device)
        return self._ecapa

    @property
    def wavlm(self) -> BlindWavLMReferee:
        if self._wavlm is None:
            self._wavlm = BlindWavLMReferee(self.device)
        return self._wavlm

    def get_anchors(self) -> List[Dict]:
        if self._anchor_embs is not None:
            return self._anchor_embs

        ANCHOR_DIR.mkdir(parents=True, exist_ok=True)
        anchors = []
        for name, voice, text in ANCHOR_SPECS:
            wav_path = ANCHOR_DIR / f"{name}.wav"
            if not wav_path.exists():
                synthesize_tts_wav(text, wav_path, voice=voice, sr=22050)
            anchors.append(
                {
                    "name": name,
                    "path": wav_path,
                    "ov": self.openvoice.embed_file(wav_path),
                    "ecapa": self.ecapa.embed_file(wav_path),
                }
            )
        self._anchor_embs = anchors
        return anchors
