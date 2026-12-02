import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from pystoi import stoi as compute_stoi

from voiceshield.models import ModelHub, load_wav_mono, sanitize_for_autograd, save_wav_pcm16

ENGINES = [
    "Chatterbox (Expressive Studio Ditto — Recommended)",
    "F5-TTS (Diffusion Flow-Matching Ditto)",
]

PRESETS = {
    "Subtle (23.5 dB — Clearest Audio)": {"target_snr": 23.5, "steps": 24, "lr": 0.0070},
    "Balanced (20.5 dB — Recommended)": {"target_snr": 20.5, "steps": 28, "lr": 0.0080},
    "Strong (18.0 dB — Maximum Clone Diversion)": {"target_snr": 18.0, "steps": 32, "lr": 0.0090},
}


@dataclass
class ShieldResult:
    engine: str
    clean_path: Path
    protected_path: Path
    random_path: Path
    plot_path: Path
    snr_protected_db: float
    snr_random_db: float
    stoi_protected: float
    stoi_random: float
    random_match_pct: float
    protected_match_pct: float
    metrics: Dict[str, Dict[str, float]]
    elapsed_sec: float


def compute_snr_db(clean: torch.Tensor, modified: torch.Tensor) -> float:
    n = min(clean.shape[-1], modified.shape[-1])
    c = clean[..., :n]
    d = modified[..., :n] - c
    p_sig = torch.mean(c.pow(2)).item()
    p_noise = torch.mean(d.pow(2)).item()
    return float(10.0 * np.log10((p_sig + 1e-12) / (p_noise + 1e-12)))


def build_speech_envelope(clean_wav: torch.Tensor, sr: int = 22050, win_ms: float = 50.0) -> torch.Tensor:
    """Smooth speech-activity envelope in [0.04, 1.0] keeping silent pauses clean."""
    win_len = max(64, int(sr * win_ms / 1000.0))
    if win_len % 2 == 0:
        win_len += 1
    rms = (
        F.avg_pool1d(clean_wav.pow(2).unsqueeze(1), win_len, stride=1, padding=win_len // 2)
        .squeeze(1)[..., : clean_wav.shape[-1]]
        .add(1e-12)
        .sqrt()
    )
    peak = rms.max().clamp(min=1e-6)
    return torch.clamp(rms / (peak * 0.24), 0.04, 1.0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())


def cosine_to_match_pct(avg_cos: float, floor: float = 0.15, ceil: float = 0.92) -> float:
    """Calibrate raw cosine similarity into an intuitive 0-100% Speaker Identity Match score."""
    pct = 100.0 * (avg_cos - floor) / max(1e-6, (ceil - floor))
    return float(np.clip(pct, 2.0, 99.0))


def _create_diagnostic_plot(
    clean_wav: torch.Tensor,
    prot_wav: torch.Tensor,
    sr: int,
    metrics: Dict[str, Dict[str, float]],
    snr_db: float,
    plot_path: Path,
) -> None:
    n = min(clean_wav.shape[-1], prot_wav.shape[-1])
    c_np = clean_wav.squeeze()[:n].detach().cpu().numpy()
    d_np = (prot_wav.squeeze()[:n] - clean_wav.squeeze()[:n]).detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.2), dpi=120)
    fig.patch.set_facecolor("#0b1120")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")

    axes[0].specgram(c_np + 1e-8, NFFT=1024, Fs=sr, noverlap=768, cmap="magma", vmin=-95, vmax=-20)
    axes[0].set_title("Original Voice Spectrogram")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    axes[0].set_ylim(0, 8000)

    axes[1].specgram(d_np + 1e-8, NFFT=1024, Fs=sr, noverlap=768, cmap="viridis", vmin=-95, vmax=-20)
    axes[1].set_title(f"Envelope-Gated Shield Signal ({snr_db:.1f} dB SNR)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_ylim(0, 8000)

    labels = list(metrics.keys())
    rand_vals = [metrics[k]["random"] for k in labels]
    prot_vals = [metrics[k]["protected"] for k in labels]
    x = np.arange(len(labels))
    w = 0.35
    b1 = axes[2].bar(x - w / 2, rand_vals, w, label="Random Noise (Same SNR)", color="#f59e0b")
    b2 = axes[2].bar(x + w / 2, prot_vals, w, label="VoiceShield (Same SNR)", color="#10b981")
    axes[2].axhline(0.42, color="#ef4444", linestyle="--", linewidth=1.1, label="Clone Risk Line")
    axes[2].axhline(0.0, color="#475569", linewidth=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=10, ha="right", fontsize=8)
    axes[2].set_ylim(-0.75, 1.12)
    axes[2].set_ylabel("Raw Cosine Similarity")
    axes[2].set_title("AI Voiceprint Similarity (Lower = Protected)")
    axes[2].legend(fontsize=7, facecolor="#0b1120", labelcolor="#f8fafc", edgecolor="#334155", loc="lower right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            h + (0.03 if h >= 0 else -0.09),
            f"{h:.2f}",
            ha="center",
            color="#f8fafc",
            fontsize=7.5,
            fontweight="bold",
        )

    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plot_path), facecolor=fig.get_facecolor())
    plt.close(fig)


def protect_audio(
    input_path: str | Path,
    out_dir: str | Path,
    engine: str = ENGINES[0],
    preset: str = "Balanced (20.5 dB — Recommended)",
    target_snr_override: Optional[float] = None,
    steps_override: Optional[int] = None,
    progress_cb=None,
) -> ShieldResult:
    """
    Wrapper ensuring torch.inference_mode(False) + torch.enable_grad() even when called
    from Gradio 6 / Colab inference-mode worker threads.
    """
    with torch.inference_mode(False), torch.enable_grad():
        return _protect_audio_impl(
            input_path=input_path,
            out_dir=out_dir,
            engine=engine,
            preset=preset,
            target_snr_override=target_snr_override,
            steps_override=steps_override,
            progress_cb=progress_cb,
        )


def _protect_audio_impl(
    input_path: str | Path,
    out_dir: str | Path,
    engine: str = ENGINES[0],
    preset: str = "Balanced (20.5 dB — Recommended)",
    target_snr_override: Optional[float] = None,
    steps_override: Optional[int] = None,
    progress_cb=None,
) -> ShieldResult:
    t0 = time.perf_counter()
    use_cb = "Chatterbox" in engine
    hub = ModelHub.get()
    device = hub.device
    ecapa = hub.ecapa
    wavlm = hub.wavlm

    from voiceshield.chatterbox_engine import get_chatterbox, unload_chatterbox
    from voiceshield.f5_engine import get_f5tts, unload_f5tts
    from voiceshield.whisper_guard import get_whisper_guard

    if use_cb:
        unload_f5tts()
        primary = get_chatterbox(device=device)
        primary_label = "Chatterbox Encoders"
    else:
        unload_chatterbox()
        primary = get_f5tts(device=device)
        primary_label = "F5-TTS Mel/Flow"

    wh_guard = get_whisper_guard(device=device)

    # Purge any inference-mode buffers/tensors across all loaded models & transforms!
    for wrapper in (ecapa, wavlm, wh_guard, primary):
        sanitize_for_autograd(wrapper)

    cfg = PRESETS.get(preset, PRESETS["Balanced (20.5 dB — Recommended)"])
    target_snr = float(target_snr_override if target_snr_override is not None else cfg["target_snr"])
    steps = int(steps_override if steps_override is not None else cfg["steps"])
    lr = float(cfg["lr"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 22050

    clean_wav = load_wav_mono(input_path, sr, trim_silence=True).to(device).clone()
    max_samples = sr * 10
    if clean_wav.shape[-1] > max_samples:
        clean_wav = clean_wav[:, :max_samples]

    tag_id = out_dir.name
    clean_path = out_dir / f"clean_{tag_id}.wav"
    protected_path = out_dir / f"protected_{tag_id}.wav"
    random_path = out_dir / f"random_{tag_id}.wav"
    plot_path = out_dir / f"diagnostics_{tag_id}.png"
    save_wav_pcm16(clean_path, clean_wav, sr)

    # Clean reference features & automatic opposite-register decoy selection
    with torch.no_grad():
        clean_16k = torchaudio.functional.resample(clean_wav, sr, 16000)
        clean_ec = ecapa.embed_diff(clean_16k).detach()
        clean_wl = wavlm.embed_diff(clean_16k).detach()
        wh_labels, clean_wh_emb = wh_guard.extract_clean_targets(clean_16k)

    anchors = hub.get_anchors()
    best_anchor = min(
        anchors,
        key=lambda a: 0.5 * _cosine(clean_ec, a["ecapa"]) + 0.5 * _cosine(clean_wl, a["wavlm"]),
    )
    decoy_wav = load_wav_mono(best_anchor["path"], sr).to(device).clone()
    decoy_ec = best_anchor["ecapa"].to(device).clone().detach()
    decoy_wl = best_anchor["wavlm"].to(device).clone().detach()

    with torch.no_grad():
        decoy_16k = torchaudio.functional.resample(decoy_wav, sr, 16000)
        _, decoy_wh_emb = wh_guard.extract_clean_targets(decoy_16k)
        if use_cb:
            c_ve, c_cp, c_mel_p = primary.extract_all_targets(clean_wav)
            d_ve, d_cp, d_mel_p = primary.extract_all_targets(decoy_wav)
        else:
            v_clean, v_decoy, c_f5_prof, d_f5_prof, p_noise, g_noise = primary.prepare_attack_targets(
                clean_wav, decoy_wav
            )

    env = build_speech_envelope(clean_wav, sr=sr)
    sig_rms = clean_wav.pow(2).mean().add(1e-12).sqrt().item()
    max_rms = sig_rms * (10.0 ** (-target_snr / 20.0))

    # Gentle 3-tap perceptual smoothing prevents harsh metallic crackle
    lp_kernel = torch.tensor([0.16, 0.68, 0.16], device=device).view(1, 1, 3)

    raw_delta = (1e-4 * torch.randn_like(clean_wav)).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([raw_delta], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.18)

    for step in range(steps):
        optimizer.zero_grad()

        d_smooth = F.conv1d(F.pad(raw_delta.unsqueeze(1), (1, 1), mode="reflect"), lp_kernel).squeeze(1)
        d_gated = d_smooth * env
        cur_rms = (d_gated.pow(2).mean() + 1e-12).sqrt()
        d_scaled = d_gated * torch.clamp(max_rms / cur_rms, max=1.0)

        x_adv = torch.clamp(clean_wav + d_scaled, -1.0, 1.0)
        x_q = x_adv + (torch.round(x_adv * 32767.0) / 32767.0 - x_adv).detach()

        # EoT: micro-shift + subtle gain jitter + 24 kHz server resampling robustness
        shift = int(torch.randint(-120, 121, (1,)).item())
        gain = float(torch.empty(1).uniform_(0.95, 1.05).item())
        x_eot = torch.clamp(torch.roll(x_q, shifts=shift, dims=-1) * gain, -1.0, 1.0)
        if step % 2 == 0:
            x_24 = torchaudio.functional.resample(x_eot, 22050, 24000)
            x_eot = torchaudio.functional.resample(x_24, 24000, 22050)[..., : clean_wav.shape[-1]]

        x_16k = torchaudio.functional.resample(x_eot, sr, 16000)

        # 1. Flagship Cloner Internal Pathway Loss
        if use_cb:
            e_ve = primary.ve_embed_diff(x_16k)
            e_cp = primary.campplus_embed_diff(x_16k)
            e_mp = primary.mel_profile_diff(x_eot)
            loss_ve = F.cosine_similarity(e_ve, c_ve).mean() - 0.90 * F.cosine_similarity(e_ve, d_ve).mean()
            loss_cp = F.cosine_similarity(e_cp, c_cp).mean() - 0.90 * F.cosine_similarity(e_cp, d_cp).mean()
            loss_mp = F.cosine_similarity(e_mp, c_mel_p).mean() - 0.85 * F.cosine_similarity(e_mp, d_mel_p).mean()
            loss_cloner = 0.85 * loss_ve + 0.90 * loss_cp + 0.55 * loss_mp
        else:
            cond_mel = primary.mel_cond_diff(x_eot, target_frames=p_noise.shape[1])
            v_adv = primary.cfm_velocity_probe(cond_mel, p_noise, g_noise)
            loss_vel = F.cosine_similarity(v_adv.flatten(1), v_clean.flatten(1)).mean() - 0.90 * F.cosine_similarity(
                v_adv.flatten(1), v_decoy.flatten(1)
            ).mean()
            adv_prof = F.normalize(cond_mel.float().mean(dim=1), p=2, dim=-1)
            loss_prof = F.cosine_similarity(adv_prof, c_f5_prof).mean() - 0.85 * F.cosine_similarity(
                adv_prof, d_f5_prof
            ).mean()
            loss_cloner = 1.05 * loss_vel + 0.65 * loss_prof

        # 2. Whisper Prompt-Alignment Disruption (run every 2nd step for 2x GPU speedup)
        loss_wh = (
            wh_guard.disruption_loss(x_16k, wh_labels, clean_wh_emb, decoy_wh_emb)
            if (step % 2 == 0)
            else torch.tensor(0.0, device=device)
        )

        # 3. Biometric Speaker Verifiers (ECAPA-TDNN + WavLM-SV)
        e_ec = ecapa.embed_diff(x_16k)
        e_wl = wavlm.embed_diff(x_16k)
        loss_bio = 0.5 * (
            F.cosine_similarity(e_ec, clean_ec).mean() - 0.85 * F.cosine_similarity(e_ec, decoy_ec).mean()
        ) + 0.5 * (F.cosine_similarity(e_wl, clean_wl).mean() - 0.85 * F.cosine_similarity(e_wl, decoy_wl).mean())

        loss = loss_cloner + 0.65 * loss_wh + 0.70 * loss_bio
        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            raw_delta.clamp_(-max_rms * 3.2, max_rms * 3.2)

        if progress_cb is not None and (step % 4 == 0 or step == steps - 1):
            progress_cb((step + 1) / steps, f"Shielding audio ({step + 1}/{steps})...")

    # Save 16-bit PCM WAVs (Protected + Exact Equal-SNR Random Noise Baseline)
    with torch.no_grad():
        d_smooth = F.conv1d(F.pad(raw_delta.unsqueeze(1), (1, 1), mode="reflect"), lp_kernel).squeeze(1)
        d_gated = d_smooth * env
        cur_rms = (d_gated.pow(2).mean() + 1e-12).sqrt()
        final_delta = d_gated * torch.clamp(max_rms / cur_rms, max=1.0)
        prot_wav = torch.clamp(clean_wav + final_delta, -1.0, 1.0)
        save_wav_pcm16(protected_path, prot_wav, sr)

        reloaded_clean = load_wav_mono(clean_path, sr)
        reloaded_prot = load_wav_mono(protected_path, sr)
        actual_noise_rms = (reloaded_prot - reloaded_clean).pow(2).mean().add(1e-12).sqrt().item()
        rand_n = torch.randn_like(reloaded_clean)
        rand_n = rand_n * (actual_noise_rms / (rand_n.pow(2).mean().add(1e-12).sqrt().item()))
        rand_wav = torch.clamp(reloaded_clean + rand_n, -1.0, 1.0)
        save_wav_pcm16(random_path, rand_wav, sr)

    # Strict disk-reloaded verification
    disk_clean = load_wav_mono(clean_path, sr)
    disk_prot = load_wav_mono(protected_path, sr)
    disk_rand = load_wav_mono(random_path, sr)

    snr_prot = compute_snr_db(disk_clean, disk_prot)
    snr_rand = compute_snr_db(disk_clean, disk_rand)

    c16 = torchaudio.functional.resample(disk_clean, sr, 16000).squeeze().numpy()
    p16 = torchaudio.functional.resample(disk_prot, sr, 16000).squeeze().numpy()
    r16 = torchaudio.functional.resample(disk_rand, sr, 16000).squeeze().numpy()
    n16 = min(len(c16), len(p16), len(r16))
    stoi_prot = float(compute_stoi(c16[:n16], p16[:n16], 16000, extended=False))
    stoi_rand = float(compute_stoi(c16[:n16], r16[:n16], 16000, extended=False))

    ec_c, ec_p, ec_r = ecapa.embed_file(clean_path), ecapa.embed_file(protected_path), ecapa.embed_file(random_path)
    wl_c, wl_p, wl_r = wavlm.embed_file(clean_path), wavlm.embed_file(protected_path), wavlm.embed_file(random_path)

    metrics = {
        "ECAPA-TDNN": {"random": _cosine(ec_c, ec_r), "protected": _cosine(ec_c, ec_p)},
        "WavLM-SV": {"random": _cosine(wl_c, wl_r), "protected": _cosine(wl_c, wl_p)},
    }
    if use_cb:
        pr_c, pr_p, pr_r = primary.embed_file(clean_path), primary.embed_file(protected_path), primary.embed_file(random_path)
        metrics[primary_label] = {"random": _cosine(pr_c, pr_r), "protected": _cosine(pr_c, pr_p)}

    def _shield_pct(col: str) -> float:
        ec_pct = cosine_to_match_pct(metrics["ECAPA-TDNN"][col], floor=0.10, ceil=0.75)
        wl_pct = cosine_to_match_pct(metrics["WavLM-SV"][col], floor=0.72, ceil=0.97)
        if use_cb:
            cb_pct = cosine_to_match_pct(metrics[primary_label][col], floor=0.18, ceil=0.80)
            return float(0.40 * ec_pct + 0.35 * cb_pct + 0.25 * wl_pct)
        return float(0.60 * ec_pct + 0.40 * wl_pct)

    _create_diagnostic_plot(disk_clean, disk_prot, sr, metrics, snr_prot, plot_path)

    return ShieldResult(
        engine=engine,
        clean_path=clean_path,
        protected_path=protected_path,
        random_path=random_path,
        plot_path=plot_path,
        snr_protected_db=snr_prot,
        snr_random_db=snr_rand,
        stoi_protected=stoi_prot,
        stoi_random=stoi_rand,
        random_match_pct=_shield_pct("random"),
        protected_match_pct=_shield_pct("protected"),
        metrics=metrics,
        elapsed_sec=time.perf_counter() - t0,
    )
