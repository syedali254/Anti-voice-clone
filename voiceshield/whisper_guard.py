"""Differentiable OpenAI Whisper Alignment Disruptor (defeats ASR-prompted Flow-Matching cloners like F5-TTS)."""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import torchaudio


class WhisperAlignmentGuard:
    """
    Computes exact differentiable Whisper log-Mel features on 16 kHz audio and
    provides cross-entropy loss to induce prompt-transcript hallucinations in
    zero-shot flow-matching cloners (e.g., F5-TTS / CosyVoice) while keeping
    human speech intelligible.
    """

    def __init__(self, device: str = "cpu"):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
        self.model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny").to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.mel_fn = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=80,
            norm="slaney",
            mel_scale="slaney",
        ).to(device)

    def diff_features(self, wav_16k: torch.Tensor) -> Tuple[torch.Tensor, int]:
        mel = self.mel_fn(wav_16k)[..., :-1]
        t_frames = min(mel.shape[-1], 3000)
        mel = mel[..., :t_frames]
        ls = torch.clamp(mel, min=1e-10).log10()
        ls = torch.maximum(ls, ls.max() - 8.0)
        ls = (ls + 4.0) / 4.0
        return F.pad(ls, (0, 3000 - t_frames)), t_frames

    @torch.no_grad()
    def extract_clean_targets(self, wav_16k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (clean_token_labels [1, L>=1], clean_encoder_pooled [1, 384]) for wav_16k."""
        arr = wav_16k.detach().cpu().squeeze().numpy()
        inp = self.processor(arr, sampling_rate=16000, return_tensors="pt").input_features.to(self.device)
        pred_ids = self.model.generate(inp, language="en", task="transcribe", max_new_tokens=64)
        labels = pred_ids[:, 1:].contiguous() if pred_ids.shape[1] > 1 else pred_ids.contiguous()

        feats, t_frames = self.diff_features(wav_16k.to(self.device))
        h = self.model.model.encoder(feats).last_hidden_state[:, : max(1, t_frames // 2), :]
        pooled = F.normalize(h.mean(dim=1), p=2, dim=-1)
        return labels, pooled

    def disruption_loss(
        self,
        wav_16k: torch.Tensor,
        clean_labels: torch.Tensor,
        clean_enc_emb: torch.Tensor,
        decoy_enc_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Minimizing this loss maximizes Whisper transcription cross-entropy (triggering prompt
        alignment failure) AND shifts Whisper encoder representations away from the victim.
        """
        feats, t_frames = self.diff_features(wav_16k)
        h = self.model.model.encoder(feats).last_hidden_state[:, : max(1, t_frames // 2), :]
        emb = F.normalize(h.mean(dim=1), p=2, dim=-1)

        enc_shift = F.cosine_similarity(emb, clean_enc_emb).mean()
        if decoy_enc_emb is not None:
            enc_shift = enc_shift - 0.6 * F.cosine_similarity(emb, decoy_enc_emb).mean()

        if clean_labels is None or clean_labels.numel() == 0:
            return enc_shift

        ce_loss = self.model(input_features=feats, labels=clean_labels).loss
        bounded_ce = torch.clamp(ce_loss, max=9.5)
        return -0.22 * bounded_ce + 0.75 * enc_shift


_WHISPER_GUARD: Optional[WhisperAlignmentGuard] = None


def get_whisper_guard(device: str) -> WhisperAlignmentGuard:
    global _WHISPER_GUARD
    if _WHISPER_GUARD is None or _WHISPER_GUARD.device != device:
        _WHISPER_GUARD = WhisperAlignmentGuard(device=device)
    return _WHISPER_GUARD
