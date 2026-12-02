"""Differentiable F5-TTS Engine (CFM/DiT Velocity-Field Pull + Mel-Formant Shift + Zero-Shot Cloner)."""
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import torchaudio

from voiceshield.models import load_wav_mono


class F5TTSEngine:
    """
    Wraps SWivid/F5-TTS (F5TTS_v1_Base) with:
      1. Direct differentiable Conditional Flow Matching (CFM / DiT) single-step velocity pull:
         forces the DiT vector field conditioned on Mel(x + delta) toward the opposite decoy speaker.
      2. Differentiable 100-bin MelSpec spectral timbre profile shift.
      3. Realistic zero-shot voice cloning (ref_text="" triggers F5-TTS's automatic Whisper alignment).
    """

    def __init__(self, device: Optional[str] = None):
        import soundfile as sf

        # Guard against PyTorch >= 2.9 torchaudio.load torchcodec DLL errors on Colab/Windows
        _orig_ta_load = torchaudio.load

        def _safe_ta_load(uri, *args, **kwargs):
            try:
                return _orig_ta_load(uri, *args, **kwargs)
            except Exception:
                data, sr_read = sf.read(str(uri), dtype="float32", always_2d=True)
                return torch.from_numpy(data.T), sr_read

        torchaudio.load = _safe_ta_load

        from f5_tts.api import F5TTS

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sr = 22050
        self.f5_sr = 24000

        with torch.inference_mode(False):
            self.api = F5TTS(model="F5TTS_v1_Base", device=self.device)
            self.cfm = self.api.ema_model
            self._sanitize_inference_tensors(self.cfm)
            # Private differentiable Vocos MelSpectrogram (matches f5_tts.model.modules.get_vocos_mel_spectrogram
            # bit-for-bit, completely immune to F5-TTS's global vocos_mel_stft_cache inference_mode pollution!)
            self.local_mel_stft = torchaudio.transforms.MelSpectrogram(
                sample_rate=24000,
                n_fft=1024,
                win_length=1024,
                hop_length=256,
                n_mels=100,
                power=1,
                center=True,
                normalized=False,
                norm=None,
            ).to(self.device)
        self.cfm.eval()
        for p in self.cfm.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _sanitize_inference_tensors(module: torch.nn.Module) -> None:
        """Clone any inference_mode tensors and clear F5-TTS's global module-level mel caches."""
        try:
            from f5_tts.model import modules as f5_mods

            f5_mods.vocos_mel_stft_cache.clear()
            f5_mods.mel_basis_cache.clear()
            f5_mods.hann_window_cache.clear()
        except Exception:
            pass
        with torch.inference_mode(False):
            for m in module.modules():
                for k, p in list(m._parameters.items()):
                    if p is not None and p.is_inference():
                        m._parameters[k] = torch.nn.Parameter(p.clone(), requires_grad=False)
                for k, b in list(m._buffers.items()):
                    if b is not None and b.is_inference():
                        m._buffers[k] = b.clone()

    def mel_cond_diff(self, wav_22k: torch.Tensor, target_frames: Optional[int] = None) -> torch.Tensor:
        """Differentiable F5-TTS 100-bin Vocos Mel tensor [1, N_frames, 100] (immune to inference_mode cache)."""
        wav_24k = torchaudio.functional.resample(wav_22k, 22050, 24000)
        mel = self.local_mel_stft(wav_24k).clamp(min=1e-5).log().permute(0, 2, 1)  # [1, N, 100]
        if target_frames is not None:
            if mel.shape[1] >= target_frames:
                mel = mel[:, :target_frames, :]
            else:
                mel = F.pad(mel, (0, 0, 0, target_frames - mel.shape[1]))
        return mel

    def cfm_velocity_probe(
        self,
        cond_mel: torch.Tensor,
        prefix_noise: torch.Tensor,
        gen_noise: torch.Tensor,
        t_scalar: float = 0.45,
    ) -> torch.Tensor:
        """
        Single-step differentiable query of F5-TTS's DiT velocity network v_theta(x_t, cond, text, t)
        with guaranteed shape alignment between cond_mel [1, N_cond, 100] and prefix_noise [1, N_cond, 100].
        """
        from f5_tts.model.utils import exists, list_str_to_idx, list_str_to_tensor

        dtype = next(self.cfm.parameters()).dtype
        n_cond = prefix_noise.shape[1]
        if cond_mel.shape[1] >= n_cond:
            cond_mel = cond_mel[:, :n_cond, :]
        else:
            cond_mel = F.pad(cond_mel, (0, 0, 0, n_cond - cond_mel.shape[1]))
        cond_mel = cond_mel.to(dtype=dtype)

        gen_len = gen_noise.shape[1]
        total_len = n_cond + gen_len

        zeros_gen = torch.zeros((1, gen_len, cond_mel.shape[-1]), device=self.device, dtype=dtype)
        step_cond = torch.cat([cond_mel, zeros_gen], dim=1)

        prefix_x = (1.0 - t_scalar) * prefix_noise.to(dtype=dtype) + t_scalar * cond_mel
        x_t = torch.cat([prefix_x, gen_noise.to(dtype=dtype)], dim=1)

        text_list = ["hello everyone this is a live voice verification test."]
        if exists(self.cfm.vocab_char_map):
            text_tensor = list_str_to_idx(text_list, self.cfm.vocab_char_map).to(self.device)
        else:
            text_tensor = list_str_to_tensor(text_list).to(self.device)

        t_tensor = torch.full((1,), t_scalar, device=self.device, dtype=dtype)
        mask = torch.ones((1, total_len), device=self.device, dtype=torch.bool)

        pred_v = self.cfm.transformer(
            x=x_t,
            cond=step_cond,
            text=text_tensor,
            time=t_tensor,
            drop_audio_cond=False,
            drop_text=False,
            mask=mask,
        )
        return pred_v[:, n_cond:, :].float()

    @torch.no_grad()
    def prepare_attack_targets(
        self, clean_wav_22k: torch.Tensor, decoy_wav_22k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_raw = self.mel_cond_diff(clean_wav_22k.to(self.device))
        d_raw = self.mel_cond_diff(decoy_wav_22k.to(self.device))
        n_cond = min(c_raw.shape[1], d_raw.shape[1], 320)

        c_mel = c_raw[:, :n_cond, :]
        d_mel = d_raw[:, :n_cond, :]

        gen_g = torch.Generator(device=self.device).manual_seed(42)
        prefix_noise = torch.randn((1, n_cond, c_mel.shape[-1]), generator=gen_g, device=self.device)
        gen_noise = torch.randn((1, 128, c_mel.shape[-1]), generator=gen_g, device=self.device)

        v_clean = self.cfm_velocity_probe(c_mel, prefix_noise, gen_noise)
        v_decoy = self.cfm_velocity_probe(d_mel, prefix_noise, gen_noise)

        c_prof = F.normalize(c_mel.float().mean(dim=1), p=2, dim=-1)
        d_prof = F.normalize(d_mel.float().mean(dim=1), p=2, dim=-1)
        return (
            v_clean.detach(),
            v_decoy.detach(),
            c_prof.detach(),
            d_prof.detach(),
            prefix_noise.detach(),
            gen_noise.detach(),
        )

    @torch.no_grad()
    def embed_file(self, wav_path: str | Path) -> torch.Tensor:
        wav = load_wav_mono(wav_path, 22050).to(self.device)
        mel = self.mel_cond_diff(wav).float()
        mean_std = torch.cat([mel.mean(dim=1), mel.std(dim=1)], dim=-1)
        return F.normalize(mean_std, p=2, dim=-1)

    def clone_from_file(
        self,
        ref_wav_path: str | Path,
        text: str,
        out_wav_path: str | Path,
        nfe_step: int = 32,
    ) -> Path:
        out_wav_path = Path(out_wav_path)
        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        self.api.infer(
            ref_file=str(ref_wav_path),
            ref_text="",
            gen_text=text,
            file_wave=str(out_wav_path),
            nfe_step=nfe_step,
            cfg_strength=2.0,
            speed=1.0,
        )
        # F5-TTS infer() runs inside inference_mode and may mutate mel_spec buffers; sanitize afterward!
        self._sanitize_inference_tensors(self.cfm)
        return out_wav_path


_F5_SINGLETON: Optional[F5TTSEngine] = None


def get_f5tts(device: Optional[str] = None) -> F5TTSEngine:
    global _F5_SINGLETON
    target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if _F5_SINGLETON is None or _F5_SINGLETON.device != target_dev:
        _F5_SINGLETON = F5TTSEngine(device=target_dev)
    return _F5_SINGLETON


def unload_f5tts() -> None:
    global _F5_SINGLETON
    if _F5_SINGLETON is not None:
        _F5_SINGLETON = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
