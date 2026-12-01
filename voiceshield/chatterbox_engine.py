"""Differentiable Resemble AI Chatterbox Engine (VoiceEncoder + CAMPPlus + S3Gen Mel + SDPA Patch)."""
from pathlib import Path
from typing import Optional, Tuple

import librosa
import torch
import torch.nn.functional as F
import torchaudio

from voiceshield.models import load_wav_mono, save_wav_pcm16


class ChatterboxEngine:
    """
    Wraps ResembleAI/chatterbox with:
      1. Automatic SDPA -> 'eager' attention patch for modern HuggingFace Transformers on Colab.
      2. Bit-exact differentiable VoiceEncoder (256-d LSTM, cuDNN-safe backward on CUDA).
      3. Bit-exact differentiable CAMPPlus x-vector speaker encoder (192-d).
      4. Differentiable 24 kHz S3Gen Mel-prompt profile for full prompt_feat diversion.
    """

    def __init__(self, device: Optional[str] = None):
        from chatterbox.tts import ChatterboxTTS

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sr = 22050
        self.s3_sr = 16000
        self.s3gen_sr = 24000

        self.tts = ChatterboxTTS.from_pretrained(device=self.device)
        self._apply_eager_attention_patch()

        # Freeze parameters while allowing input-tensor autograd
        for mod in (self.tts.ve, self.tts.t3, self.tts.s3gen):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

        # Precompute exact VoiceEncoder 40-mel filterbank basis matching chatterbox.models.voice_encoder.melspec
        hp = self.tts.ve.hp
        mel_np = librosa.filters.mel(
            sr=hp.sample_rate, n_fft=hp.n_fft, n_mels=hp.num_mels, fmin=hp.fmin, fmax=hp.fmax
        )
        self.ve_mel_basis = torch.from_numpy(mel_np).float().to(self.device)
        self.ve_window = torch.hann_window(hp.win_size, device=self.device)

        # 24 kHz Mel spectrogram for S3Gen prompt_feat spectral profile shift
        self.mel_24k = torchaudio.transforms.MelSpectrogram(
            sample_rate=24000, n_fft=1024, win_length=1024, hop_length=256, n_mels=80
        ).to(self.device)

    def _apply_eager_attention_patch(self) -> None:
        """Prevent ValueError: output_attentions=True not supported with SDPA on Transformers >= 4.36."""
        try:
            tfmr = self.tts.t3.tfmr
            if hasattr(tfmr, "set_attn_implementation"):
                tfmr.set_attn_implementation("eager")
            if hasattr(tfmr, "config"):
                tfmr.config._attn_implementation = "eager"
                tfmr.config.attn_implementation = "eager"
        except Exception:
            pass

    def ve_embed_diff(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """Bit-exact differentiable VoiceEncoder 256-d speaker embedding (CUDA LSTM safe)."""
        hp = self.tts.ve.hp
        stft = torch.stft(
            wav_16k,
            n_fft=hp.n_fft,
            hop_length=hp.hop_size,
            win_length=hp.win_size,
            window=self.ve_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag_pow = stft.abs().pow(hp.mel_power)  # [B, F, T]
        mel = torch.matmul(self.ve_mel_basis, mag_pow).transpose(1, 2)  # [B, T, 40]

        win = hp.ve_partial_frames  # 160
        step = win // 2  # 80
        if mel.shape[1] < win:
            mel = F.pad(mel, (0, 0, 0, win - mel.shape[1]))
        partials = mel.unfold(1, win, step).permute(0, 1, 3, 2).reshape(-1, win, hp.num_mels)

        # Use train() on VoiceEncoder during forward so CUDA cuDNN fast LSTM backward works
        # (VoiceEncoder contains ONLY nn.LSTM(dropout=0) + nn.Linear — zero BatchNorm/Dropout!)
        was_training = self.tts.ve.training
        self.tts.ve.train()
        try:
            p_embs = self.tts.ve.forward(partials.float())  # [N_partials, 256]
        finally:
            self.tts.ve.train(was_training)
        mean_emb = p_embs.mean(dim=0, keepdim=True)
        return F.normalize(mean_emb, p=2, dim=-1)

    def campplus_embed_diff(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """Bit-exact differentiable CAMPPlus 192-d x-vector used by S3Gen."""
        fbank = torchaudio.compliance.kaldi.fbank(wav_16k.float(), num_mel_bins=80, sample_frequency=16000)
        fbank = (fbank - fbank.mean(dim=0, keepdim=True)).unsqueeze(0)  # [1, T, 80]
        xvec = self.tts.s3gen.speaker_encoder.forward(fbank.to(dtype=torch.float32))
        return F.normalize(xvec, p=2, dim=-1)

    def mel_profile_diff(self, wav_22k: torch.Tensor) -> torch.Tensor:
        """Differentiable 24 kHz log-Mel spectral timbre profile targeting S3Gen prompt_feat."""
        wav_24k = torchaudio.functional.resample(wav_22k, 22050, 24000)
        log_mel = torch.log(torch.clamp(self.mel_24k(wav_24k), min=1e-5))
        return F.normalize(log_mel.mean(dim=-1), p=2, dim=-1)  # [1, 80]

    @torch.no_grad()
    def extract_all_targets(self, wav_22k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = wav_22k.to(self.device)
        w16 = torchaudio.functional.resample(w, 22050, 16000)
        return self.ve_embed_diff(w16), self.campplus_embed_diff(w16), self.mel_profile_diff(w)

    @torch.no_grad()
    def embed_file(self, wav_path: str | Path) -> torch.Tensor:
        """Combined normalized [VE || CAMPPlus] speaker identity vector for evaluation."""
        wav_22k = load_wav_mono(wav_path, 22050).to(self.device)
        w16 = torchaudio.functional.resample(wav_22k, 22050, 16000)
        ve = self.ve_embed_diff(w16)
        cp = self.campplus_embed_diff(w16)
        return F.normalize(torch.cat([ve, cp], dim=-1), p=2, dim=-1)

    @torch.no_grad()
    def clone_from_file(
        self,
        ref_wav_path: str | Path,
        text: str,
        out_wav_path: str | Path,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
    ) -> Path:
        wav_out = self.tts.generate(
            text=text,
            audio_prompt_path=str(ref_wav_path),
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
        )
        save_wav_pcm16(out_wav_path, wav_out, self.tts.sr)
        return Path(out_wav_path)


_CHATTERBOX_SINGLETON: Optional[ChatterboxEngine] = None


def get_chatterbox(device: Optional[str] = None) -> ChatterboxEngine:
    global _CHATTERBOX_SINGLETON
    target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if _CHATTERBOX_SINGLETON is None or _CHATTERBOX_SINGLETON.device != target_dev:
        _CHATTERBOX_SINGLETON = ChatterboxEngine(device=target_dev)
    return _CHATTERBOX_SINGLETON


def unload_chatterbox() -> None:
    global _CHATTERBOX_SINGLETON
    if _CHATTERBOX_SINGLETON is not None:
        _CHATTERBOX_SINGLETON = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
