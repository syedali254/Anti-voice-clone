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

from voiceshield.models import ModelHub, load_wav_mono, save_wav_pcm16

PRESETS = {
    "Clean (Subtle, 27 dB SNR)": {"target_snr": 27.0, "steps": 22, "lr": 0.005},
    "Balanced (Recommended, 24 dB SNR)": {"target_snr": 24.0, "steps": 24, "lr": 0.006},
    "Strong (Max Channel Survival, 20 dB SNR)": {"target_snr": 20.0, "steps": 28, "lr": 0.007},
}


@dataclass
class ShieldResult:
    clean_path: Path
    protected_path: Path
    random_path: Path
    plot_path: Path
    decoy_name: str
    snr_protected_db: float
    snr_random_db: float
    stoi_protected: float
    stoi_random: float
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
    """
    Smooth temporal speech-activity envelope in [0.03, 1.0].
    Concentrates adversarial perturbation inside spoken words so pauses stay virtually silent
    while keeping a minimal 0.03 floor so trailing RNN/GRU states still shift reliably.
    """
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
    return torch.clamp(rms / (peak * 0.25), 0.03, 1.0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())


def _create_diagnostic_plot(
    clean_wav: torch.Tensor,
    prot_wav: torch.Tensor,
    sr: int,
    metrics: Dict[str, Dict[str, float]],
    snr_db: float,
    plot_path: Path,
) -> None:
    n = min(clean_wav.shape[-1], prot_wav.shape[-1])
    c_np = clean_wav.squeeze()[:n].cpu().numpy()
    d_np = (prot_wav.squeeze()[:n] - clean_wav.squeeze()[:n]).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")

    # 1. Clean Spectrogram
    axes[0].specgram(c_np + 1e-8, NFFT=1024, Fs=sr, noverlap=768, cmap="magma", vmin=-95, vmax=-20)
    axes[0].set_title("Clean Voice Spectrogram")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    axes[0].set_ylim(0, 8000)

    # 2. Perturbation Heatmap (envelope-gated inside spoken words)
    axes[1].specgram(d_np + 1e-8, NFFT=1024, Fs=sr, noverlap=768, cmap="viridis", vmin=-95, vmax=-20)
    axes[1].set_title(f"VoiceShield Perturbation Only (SNR {snr_db:.1f} dB)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_ylim(0, 8000)

    # 3. Equal-SNR Random Noise vs. VoiceShield Voiceprint Similarity
    labels = list(metrics.keys())
    rand_vals = [metrics[k]["random"] for k in labels]
    prot_vals = [metrics[k]["protected"] for k in labels]
    x = np.arange(len(labels))
    w = 0.35
    b1 = axes[2].bar(x - w / 2, rand_vals, w, label="Random Noise (Same SNR)", color="#f59e0b")
    b2 = axes[2].bar(x + w / 2, prot_vals, w, label="VoiceShield (Same SNR)", color="#10b981")
    axes[2].axhline(0.45, color="#ef4444", linestyle="--", linewidth=1.1, label="Clone Risk Threshold")
    axes[2].axhline(0.0, color="#64748b", linewidth=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=10, ha="right", fontsize=8)
    axes[2].set_ylim(-0.85, 1.12)
    axes[2].set_ylabel("Speaker Cosine Similarity")
    axes[2].set_title("Voiceprint Similarity (Lower = Better Defense)")
    axes[2].legend(fontsize=7, facecolor="#0f172a", labelcolor="#f8fafc", edgecolor="#334155", loc="lower right")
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
    preset: str = "Balanced (Recommended, 24 dB SNR)",
    target_snr_override: Optional[float] = None,
    steps_override: Optional[int] = None,
    include_wavlm_in_opt: bool = False,
    progress_cb=None,
) -> ShieldResult:
    """
    Immunize an audio clip using Speech-Envelope-Gated SNR-Ball Ensemble Optimization
    with Opposite-Voice Decoy Pulling, 16-bit PCM STE, and EoT micro-shift robustness.
    Also generates an exact Equal-SNR Random Noise control and evaluates strictly on saved disk WAVs.
    """
    import time

    t0 = time.perf_counter()
    hub = ModelHub.get()
    ov = hub.openvoice
    ecapa = hub.ecapa
    wavlm = hub.wavlm

    cfg = PRESETS.get(preset, PRESETS["Balanced (Recommended, 24 dB SNR)"])
    target_snr = float(target_snr_override if target_snr_override is not None else cfg["target_snr"])
    steps = int(steps_override if steps_override is not None else cfg["steps"])
    lr = float(cfg["lr"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = ov.sr  # 22050 Hz

    clean_wav = load_wav_mono(input_path, sr, trim_silence=True).to(hub.device)
    max_samples = sr * 10  # Cap at 10s for fast CPU turnaround
    if clean_wav.shape[-1] > max_samples:
        clean_wav = clean_wav[:, :max_samples]

    clean_path = out_dir / "clean_22k.wav"
    protected_path = out_dir / "protected.wav"
    random_path = out_dir / "random_same_snr.wav"
    plot_path = out_dir / "diagnostics.png"
    save_wav_pcm16(clean_path, clean_wav, sr)

    # Clean reference embeddings
    with torch.no_grad():
        clean_ov = ov.embed_diff(clean_wav).detach()
        clean_16k = torchaudio.functional.resample(clean_wav, sr, 16000)
        clean_ec = ecapa.embed_diff(clean_16k).detach()
        clean_wl = wavlm.embed_diff(clean_16k).detach() if include_wavlm_in_opt else None

    # Automatically pick the most opposite real human anchor voice
    anchors = hub.get_anchors()
    best_anchor = min(
        anchors,
        key=lambda a: 0.5 * _cosine(clean_ov, a["ov"]) + 0.5 * _cosine(clean_ec, a["ecapa"]),
    )
    decoy_ov = best_anchor["ov"].detach()
    decoy_ec = best_anchor["ecapa"].detach()

    # Smooth speech-activity envelope + exact RMS ceiling from target SNR
    env = build_speech_envelope(clean_wav, sr=sr)
    sig_rms = clean_wav.pow(2).mean().add(1e-12).sqrt().item()
    max_rms = sig_rms * (10.0 ** (-target_snr / 20.0))

    raw_delta = (1e-4 * torch.randn_like(clean_wav)).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([raw_delta], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.2)

    for step in range(steps):
        optimizer.zero_grad()

        # 1. Envelope-gate & project strictly into exact SNR ball (add 1e-12 INSIDE sqrt!)
        d_gated = raw_delta * env
        cur_rms = (d_gated.pow(2).mean() + 1e-12).sqrt()
        d_scaled = d_gated * torch.clamp(max_rms / cur_rms, max=1.0)

        x_adv = torch.clamp(clean_wav + d_scaled, -1.0, 1.0)
        # Straight-Through 16-bit PCM quantization
        x_q = x_adv + (torch.round(x_adv * 32767.0) / 32767.0 - x_adv).detach()

        # Lightweight EoT (micro-shift + subtle channel jitter) for WAV/MP3/Opus survival
        shift = int(torch.randint(-80, 81, (1,)).item())
        x_eot = torch.roll(x_q, shifts=shift, dims=-1) + 1.5e-4 * torch.randn_like(x_q)

        # Surrogate 1: OpenVoice V2 Tone-Color Encoder
        emb_ov = ov.embed_diff(x_eot)
        loss_ov = F.cosine_similarity(emb_ov, clean_ov).mean() - 0.85 * F.cosine_similarity(emb_ov, decoy_ov).mean()

        # Surrogate 2: SpeechBrain ECAPA-TDNN Biometric Encoder
        x_eot_16k = torchaudio.functional.resample(x_eot, sr, 16000)
        emb_ec = ecapa.embed_diff(x_eot_16k)
        loss_ec = F.cosine_similarity(emb_ec, clean_ec).mean() - 0.85 * F.cosine_similarity(emb_ec, decoy_ec).mean()

        # Smoothness regularizer removes harsh high-frequency static/crackle
        smooth_pen = (d_scaled[:, 1:] - d_scaled[:, :-1]).pow(2).mean() * 4.0

        loss = 0.65 * loss_ov + 0.55 * loss_ec + smooth_pen
        if include_wavlm_in_opt and clean_wl is not None:
            emb_wl = wavlm.embed_diff(x_eot_16k)
            loss = loss + 0.45 * F.cosine_similarity(emb_wl, clean_wl).mean()

        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            raw_delta.clamp_(-max_rms * 3.2, max_rms * 3.2)

        if progress_cb is not None and (step % 4 == 0 or step == steps - 1):
            progress_cb((step + 1) / steps, f"Optimizing step {step + 1}/{steps}...")

    # Finalize protected WAV and exact Equal-SNR Random Noise baseline
    with torch.no_grad():
        d_gated = raw_delta * env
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

    # STRICT DISK-RELOADED EVALUATION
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

    ov_c, ov_p, ov_r = ov.embed_file(clean_path), ov.embed_file(protected_path), ov.embed_file(random_path)
    ec_c, ec_p, ec_r = ecapa.embed_file(clean_path), ecapa.embed_file(protected_path), ecapa.embed_file(random_path)
    wl_c, wl_p, wl_r = wavlm.embed_file(clean_path), wavlm.embed_file(protected_path), wavlm.embed_file(random_path)

    wavlm_label = "WavLM-SV (Surrogate)" if include_wavlm_in_opt else "WavLM-SV (Blind Judge)"
    metrics = {
        "OpenVoice V2": {"random": _cosine(ov_c, ov_r), "protected": _cosine(ov_c, ov_p)},
        "ECAPA-TDNN": {"random": _cosine(ec_c, ec_r), "protected": _cosine(ec_c, ec_p)},
        wavlm_label: {"random": _cosine(wl_c, wl_r), "protected": _cosine(wl_c, wl_p)},
    }

    _create_diagnostic_plot(disk_clean, disk_prot, sr, metrics, snr_prot, plot_path)

    return ShieldResult(
        clean_path=clean_path,
        protected_path=protected_path,
        random_path=random_path,
        plot_path=plot_path,
        decoy_name=best_anchor["name"],
        snr_protected_db=snr_prot,
        snr_random_db=snr_rand,
        stoi_protected=stoi_prot,
        stoi_random=stoi_rand,
        metrics=metrics,
        elapsed_sec=time.perf_counter() - t0,
    )
