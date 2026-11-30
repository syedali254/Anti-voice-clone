"""Differentiable Coqui XTTS-v2 Engine (High-Fidelity End-to-End Zero-Shot Voice Cloner + Surrogate)."""
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import torchaudio
from huggingface_hub import snapshot_download

from voiceshield.models import CKPT_DIR, load_wav_mono, save_wav_pcm16


class XTTSv2Model:
    """
    Loads Coqui XTTS-v2 directly via Xtts.init_from_config (no espeak-ng required).
    Exposes:
      - 100% differentiable speaker_encoder (HiFiGAN ResNet, [1, 512])
      - 100% differentiable gpt.get_style_emb (PerceiverResampler, [1, 32, 1024])
      - Official untouched XTTS-v2 zero-shot voice cloning inference (24 kHz output)
    """

    def __init__(self, device: str = "cpu"):
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        self.device = device
        self.sr = 22050
        self.out_sr = 24000

        ckpt_dir = CKPT_DIR / "xtts_v2"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if not (ckpt_dir / "model.pth").exists():
            snapshot_download(
                repo_id="coqui/XTTS-v2",
                local_dir=str(ckpt_dir),
                allow_patterns=[
                    "config.json",
                    "model.pth",
                    "vocab.json",
                    "mel_stats.pth",
                    "dvae.pth",
                    "speakers_xtts.pth",
                ],
            )

        self.config = XttsConfig()
        self.config.load_json(str(ckpt_dir / "config.json"))
        self.model = Xtts(self.config)
        self.model.load_checkpoint(self.config, checkpoint_dir=str(ckpt_dir), eval=True)
        self.model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Pre-cached differentiable MelSpectrogram matching XTTS-v2 wav_to_mel_cloning bit-for-bit
        self.mel_stft = torchaudio.transforms.MelSpectrogram(
            n_fft=2048,
            hop_length=256,
            win_length=1024,
            power=2,
            normalized=False,
            sample_rate=22050,
            f_min=0,
            f_max=8000,
            n_mels=80,
            norm="slaney",
        ).to(device)
        self.mel_norms = self.model.mel_stats.to(device).unsqueeze(0).unsqueeze(-1)

    def speaker_emb_diff(self, wav_22k: torch.Tensor) -> torch.Tensor:
        """Differentiable XTTS-v2 HiFiGAN ResNet speaker embedding [1, 512] (L2-normalized)."""
        wav_16k = torchaudio.functional.resample(wav_22k, 22050, 16000)
        emb = self.model.hifigan_decoder.speaker_encoder.forward(wav_16k, l2_norm=True)
        return F.normalize(emb, p=2, dim=-1)

    def gpt_cond_diff(self, wav_22k: torch.Tensor, max_len_sec: int = 12, chunk_sec: int = 6) -> torch.Tensor:
        """Differentiable XTTS-v2 GPT PerceiverResampler conditioning latent [1, 32, 1024]."""
        audio = wav_22k[:, : 22050 * max_len_sec]
        chunk_samples = 22050 * chunk_sec
        min_samples = int(22050 * 0.35)

        style_embs = []
        for i in range(0, audio.shape[1], chunk_samples):
            chunk = audio[:, i : i + chunk_samples]
            if chunk.shape[-1] < min_samples:
                continue
            mel = self.mel_stft(chunk)
            mel = torch.log(torch.clamp(mel, min=1e-5)) / self.mel_norms
            style_emb = self.model.gpt.get_style_emb(mel, None)  # [1, 1024, 32]
            style_embs.append(style_emb)

        if not style_embs:
            mel = self.mel_stft(audio)
            mel = torch.log(torch.clamp(mel, min=1e-5)) / self.mel_norms
            cond_latent = self.model.gpt.get_style_emb(mel, None)
        else:
            cond_latent = torch.stack(style_embs).mean(dim=0)
        return cond_latent.transpose(1, 2)  # [1, 32, 1024]

    @torch.no_grad()
    def latents_from_file(self, wav_path: str | Path) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract exact (gpt_cond_latent [1, 32, 1024], speaker_emb [1, 512]) from disk WAV."""
        wav = load_wav_mono(wav_path, self.sr).to(self.device)
        gpt_lat = self.gpt_cond_diff(wav)
        spk_emb = self.speaker_emb_diff(wav)
        return gpt_lat, spk_emb

    @torch.no_grad()
    def embed_file(self, wav_path: str | Path) -> torch.Tensor:
        """Normalized XTTS speaker embedding [1, 512] from disk WAV."""
        _, spk_emb = self.latents_from_file(wav_path)
        return spk_emb

    @torch.no_grad()
    def clone_from_file(
        self,
        ref_wav_path: str | Path,
        text: str,
        out_wav_path: str | Path,
        language: str = "en",
        temperature: float = 0.65,
    ) -> Path:
        """Run official untouched XTTS-v2 zero-shot voice cloning on any saved audio file."""
        # Load via soundfile (avoids Windows libtorchcodec DLL error) then call official XTTS extractors!
        audio = load_wav_mono(ref_wav_path, self.sr).to(self.device)
        audio = audio[:, : self.sr * 12]
        speaker_embedding = self.model.get_speaker_embedding(audio, self.sr)
        gpt_cond_latent = self.model.get_gpt_cond_latents(audio, self.sr, length=12, chunk_length=6)
        out = self.model.inference(
            text=text,
            language=language,
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=temperature,
            length_penalty=1.0,
            repetition_penalty=2.5,
            top_k=50,
            top_p=0.85,
            enable_text_splitting=True,
        )
        wav_tensor = torch.as_tensor(out["wav"], dtype=torch.float32).unsqueeze(0)
        save_wav_pcm16(out_wav_path, wav_tensor, self.out_sr)
        return Path(out_wav_path)


_XTTS_SINGLETON: Optional[XTTSv2Model] = None


def get_xtts() -> XTTSv2Model:
    global _XTTS_SINGLETON
    if _XTTS_SINGLETON is None:
        _XTTS_SINGLETON = XTTSv2Model(device="cpu")
    return _XTTS_SINGLETON
