import asyncio
import os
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

_HANN_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def sanitize_for_autograd(obj, _seen: Optional[set] = None) -> None:
    """
    Recursively clone any parameters, buffers, or tensor attributes created inside torch.inference_mode()
    across arbitrarily nested Python wrappers and nn.Modules so autograd never crashes.
    """
    if obj is None:
        return
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return
    _seen.add(oid)

    with torch.inference_mode(False):
        if isinstance(obj, torch.nn.Module):
            for m in obj.modules():
                _seen.add(id(m))
                for k, p in list(m._parameters.items()):
                    if p is not None and p.is_inference():
                        m._parameters[k] = torch.nn.Parameter(p.clone(), requires_grad=False)
                for k, b in list(m._buffers.items()):
                    if b is not None and b.is_inference():
                        m._buffers[k] = b.clone()
        if hasattr(obj, "__dict__"):
            for k, v in list(obj.__dict__.items()):
                if k.startswith("__"):
                    continue
                if torch.is_tensor(v) and v.is_inference():
                    setattr(obj, k, v.clone())
                elif isinstance(v, torch.nn.Module) or hasattr(v, "__dict__"):
                    sanitize_for_autograd(v, _seen)


def spectrogram_torch_diff(
    y: torch.Tensor,
    n_fft: int,
    hop_size: int,
    win_size: int,
) -> torch.Tensor:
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
    """Load any audio file (wav/mp3/ogg/m4a/webm) -> [1, T] float32."""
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
        pad = int(0.08 * target_sr)
        s = max(0, int(idx[0]) - pad)
        e = min(len(arr), int(idx[1]) + pad)
        if e - s >= int(0.8 * target_sr):
            wav = wav[:, s:e]

    peak = wav.abs().max().item()
    if peak > 0.95:
        wav = wav * (0.95 / peak)
    elif trim_silence and 0.02 < peak < 0.55:
        wav = wav * (0.85 / peak)
    return wav


def save_wav_pcm16(path: str | Path, wav: torch.Tensor, sr: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = wav.detach().cpu().squeeze().clamp(-1.0, 1.0).numpy()
    sf.write(str(path), arr, sr, subtype="PCM_16")


class ECAPAModel:
    """Differentiable SpeechBrain ECAPA-TDNN speaker verifier (GPU/CPU + Windows safe)."""

    def __init__(self, device: Optional[str] = None):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.device = device or default_device()
        self.sr = 16000
        save_dir = CKPT_DIR / "ecapa"
        save_dir.mkdir(parents=True, exist_ok=True)
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(save_dir),
            run_opts={"device": self.device},
            local_strategy=LocalStrategy.COPY,
        )
        self.classifier.eval()
        for p in self.classifier.parameters():
            p.requires_grad_(False)

    def embed_diff(self, wav_16k: torch.Tensor) -> torch.Tensor:
        wav_16k = wav_16k.to(self.device)
        wav_lens = torch.ones(wav_16k.shape[0], device=self.device)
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


class WavLMVerifier:
    """Microsoft WavLM-Base-Plus-SV Transformer Biometric Verifier & Surrogate."""

    def __init__(self, device: Optional[str] = None):
        from transformers import WavLMForXVector

        self.device = device or default_device()
        self.sr = 16000
        self.model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def embed_diff(self, wav_16k: torch.Tensor) -> torch.Tensor:
        wav_16k = wav_16k.to(self.device)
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


def _synth_harmonic_fallback(out_wav: Path, sr: int = 22050, f0: float = 195.0, dur: float = 5.0) -> Path:
    """Cross-platform deterministic voiced harmonic fallback if offline on Linux without TTS."""
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    sig = np.zeros_like(t)
    for k, amp in [(1, 0.45), (2, 0.28), (3, 0.16), (4, 0.09), (5, 0.05)]:
        sig += amp * np.sin(2 * np.pi * (f0 * k) * t * (1.0 + 0.015 * np.sin(2 * np.pi * 3.5 * t)))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.2 * t)
    sig = (sig * env * 0.7).astype(np.float32)
    sf.write(str(out_wav), sig, sr, subtype="PCM_16")
    return out_wav


def synthesize_tts_wav(
    text: str,
    out_wav: str | Path,
    voice: str = "en-IN-PrabhatNeural",
    sr: int = 22050,
) -> Path:
    """Synthesize clean speech via edge-tts with OS-safe offline fallback (Windows SAPI / Linux harmonic)."""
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

    if os.name == "nt":
        raw_wav = out_wav.with_suffix(".sapi.wav")
        safe_text = text.replace("'", " ").replace('"', " ")
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{raw_wav}'); "
            f"$s.Speak('{safe_text}'); "
            "$s.Dispose();"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_wav), "-ac", "1", "-ar", str(sr), str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw_wav.unlink(missing_ok=True)
        return out_wav

    f0_guess = 225.0 if ("Jenny" in voice or "Natasha" in voice) else 105.0
    return _synth_harmonic_fallback(out_wav, sr=sr, f0=f0_guess)


ANCHOR_SPECS = [
    ("male_deep", "en-US-ChristopherNeural", "Security systems must protect human identity from unauthorized voice cloning."),
    ("male_british", "en-GB-RyanNeural", "Adversarial audio signals hide beneath vocal harmonics without changing speech clarity."),
    ("female_bright", "en-US-JennyNeural", "Artificial intelligence voice synthesis requires only a few seconds of clean audio."),
    ("female_aus", "en-AU-NatashaNeural", "Proactive acoustic immunization stops biometric theft before recordings leave your device."),
]


class ModelHub:
    """GPU/CPU-aware singleton hub for speaker verifiers and anchor decoys."""

    _instance: Optional["ModelHub"] = None

    def __init__(self, device: Optional[str] = None):
        self.device = device or default_device()
        self._ecapa: Optional[ECAPAModel] = None
        self._wavlm: Optional[WavLMVerifier] = None
        self._anchor_embs: Optional[List[Dict]] = None

    @classmethod
    def get(cls) -> "ModelHub":
        if cls._instance is None:
            cls._instance = cls(device=default_device())
        return cls._instance

    @property
    def ecapa(self) -> ECAPAModel:
        if self._ecapa is None:
            self._ecapa = ECAPAModel(self.device)
        return self._ecapa

    @property
    def wavlm(self) -> WavLMVerifier:
        if self._wavlm is None:
            self._wavlm = WavLMVerifier(self.device)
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
                    "ecapa": self.ecapa.embed_file(wav_path),
                    "wavlm": self.wavlm.embed_file(wav_path),
                }
            )
        self._anchor_embs = anchors
        return anchors
