import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch.nn.functional as F

from voiceshield.models import ModelHub
from voiceshield.shield import ENGINES, cosine_to_match_pct


@dataclass
class CloneAttackResult:
    engine: str
    clone_clean_path: Path
    clone_random_path: Path
    clone_protected_path: Path
    clean_match_pct: float
    random_match_pct: float
    protected_match_pct: float
    scores: Dict[str, Dict[str, float]]
    verdict: str
    elapsed_sec: float


def _cos(a, b) -> float:
    return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())


def calibrated_clone_match_pct(
    ecapa_sim: float,
    wavlm_sim: float,
    cb_sim: Optional[float] = None,
) -> float:
    """
    Calibrate each biometric speaker verifier on its true speaker-separation range:
      - ECAPA-TDNN: different speaker <= 0.12, same speaker clone >= 0.52
      - Microsoft WavLM-SV: compressed cone where Microsoft threshold = 0.86 (0.80 -> low, 0.96 -> high)
      - Chatterbox (VE + CAMPPlus): different speaker <= 0.18, same speaker >= 0.68
    Never uses raw negative log-Mel averages (which stay ~0.95 even across strangers).
    """
    ec_pct = cosine_to_match_pct(ecapa_sim, floor=0.10, ceil=0.54)
    wl_pct = cosine_to_match_pct(wavlm_sim, floor=0.80, ceil=0.96)
    if cb_sim is not None:
        cb_pct = cosine_to_match_pct(cb_sim, floor=0.18, ceil=0.68)
        return float(0.45 * ec_pct + 0.35 * cb_pct + 0.20 * wl_pct)
    return float(0.70 * ec_pct + 0.30 * wl_pct)


def _get_active_cloner(engine: str):
    hub = ModelHub.get()
    from voiceshield.chatterbox_engine import get_chatterbox, unload_chatterbox
    from voiceshield.f5_engine import get_f5tts, unload_f5tts

    if "Chatterbox" in engine:
        unload_f5tts()
        return get_chatterbox(device=hub.device), True
    unload_chatterbox()
    return get_f5tts(device=hub.device), False


def clone_single_voice(
    ref_wav_path: str | Path,
    text: str,
    out_wav_path: str | Path,
    engine: str = ENGINES[0],
) -> Path:
    """Clone a single reference voice speaking arbitrary text with Chatterbox or F5-TTS."""
    out_wav_path = Path(out_wav_path)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cloner, _ = _get_active_cloner(engine)
    return cloner.clone_from_file(ref_wav_path, text, out_wav_path)


def grade_clone_against_victim(
    victim_clean_path: str | Path,
    cloned_wav_path: str | Path,
    engine: str = ENGINES[0],
) -> Tuple[float, Dict[str, float]]:
    """Return (calibrated Identity Match %, raw biometric verifier dictionary)."""
    hub = ModelHub.get()
    cloner, is_cb = _get_active_cloner(engine)

    ec_sim = _cos(hub.ecapa.embed_file(victim_clean_path), hub.ecapa.embed_file(cloned_wav_path))
    wl_sim = _cos(hub.wavlm.embed_file(victim_clean_path), hub.wavlm.embed_file(cloned_wav_path))
    raw: Dict[str, float] = {"ECAPA-TDNN": ec_sim, "Microsoft WavLM-SV": wl_sim}

    cb_sim = None
    if is_cb:
        cb_sim = _cos(cloner.embed_file(victim_clean_path), cloner.embed_file(cloned_wav_path))
        raw["Chatterbox Speaker"] = cb_sim

    pct = calibrated_clone_match_pct(ec_sim, wl_sim, cb_sim)
    return pct, raw


def run_cloning_attack(
    clean_ref_path: str | Path,
    protected_ref_path: str | Path,
    random_ref_path: str | Path,
    scam_text: str,
    out_dir: str | Path,
    engine: str = ENGINES[0],
) -> CloneAttackResult:
    """
    Synthesize target sentence from Original, Equal-SNR Random Noise, and VoiceShield Protected
    using Chatterbox or F5-TTS, and compute calibrated Speaker Identity Match (%) + raw metrics.
    """
    t0 = time.perf_counter()
    hub = ModelHub.get()
    ecapa = hub.ecapa
    wavlm = hub.wavlm
    cloner, is_cb = _get_active_cloner(engine)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clone_clean = cloner.clone_from_file(clean_ref_path, scam_text, out_dir / "clone_from_clean.wav")
    clone_rand = cloner.clone_from_file(random_ref_path, scam_text, out_dir / "clone_from_random.wav")
    clone_prot = cloner.clone_from_file(protected_ref_path, scam_text, out_dir / "clone_from_protected.wav")

    ec_ref = ecapa.embed_file(clean_ref_path)
    wl_ref = wavlm.embed_file(clean_ref_path)

    scores: Dict[str, Dict[str, float]] = {
        "ECAPA-TDNN": {
            "clone_clean": _cos(ec_ref, ecapa.embed_file(clone_clean)),
            "clone_random": _cos(ec_ref, ecapa.embed_file(clone_rand)),
            "clone_protected": _cos(ec_ref, ecapa.embed_file(clone_prot)),
        },
        "Microsoft WavLM-SV": {
            "clone_clean": _cos(wl_ref, wavlm.embed_file(clone_clean)),
            "clone_random": _cos(wl_ref, wavlm.embed_file(clone_rand)),
            "clone_protected": _cos(wl_ref, wavlm.embed_file(clone_prot)),
        },
    }

    if is_cb:
        cb_ref = cloner.embed_file(clean_ref_path)
        scores["Chatterbox Speaker"] = {
            "clone_clean": _cos(cb_ref, cloner.embed_file(clone_clean)),
            "clone_random": _cos(cb_ref, cloner.embed_file(clone_rand)),
            "clone_protected": _cos(cb_ref, cloner.embed_file(clone_prot)),
        }

    def _pct_for(col: str) -> float:
        return calibrated_clone_match_pct(
            scores["ECAPA-TDNN"][col],
            scores["Microsoft WavLM-SV"][col],
            scores["Chatterbox Speaker"][col] if is_cb else None,
        )

    clean_pct = _pct_for("clone_clean")
    rand_pct = _pct_for("clone_random")
    prot_pct = _pct_for("clone_protected")

    if clean_pct - prot_pct >= 20.0 or prot_pct < 45.0:
        verdict = "CLONE BLOCKED — Synthesized voice shifted away from original speaker"
    else:
        verdict = "PARTIAL DIVERSION — Switch Strength to 'Strong (18.0 dB)' for stronger shift"

    return CloneAttackResult(
        engine=engine,
        clone_clean_path=clone_clean,
        clone_random_path=clone_rand,
        clone_protected_path=clone_prot,
        clean_match_pct=clean_pct,
        random_match_pct=rand_pct,
        protected_match_pct=prot_pct,
        scores=scores,
        verdict=verdict,
        elapsed_sec=time.perf_counter() - t0,
    )


def test_channel_survival(
    clean_path: str | Path,
    protected_path: str | Path,
    out_dir: str | Path,
    engine: str = ENGINES[0],
) -> Dict[str, Dict[str, float]]:
    hub = ModelHub.get()
    ecapa, wavlm = hub.ecapa, hub.wavlm
    cloner, is_cb = _get_active_cloner(engine)

    out_dir = Path(out_dir) / "channel_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    ec_ref = ecapa.embed_file(clean_path)
    wl_ref = wavlm.embed_file(clean_path)
    cb_ref = cloner.embed_file(clean_path) if is_cb else None

    channels = {
        "Original Protected WAV": Path(protected_path),
        "Instagram / YouTube (MP3 128k)": out_dir / "prot_mp3_128k.mp3",
        "WhatsApp Voice Note (Opus 32k)": out_dir / "prot_whatsapp.ogg",
        "Phone Call Line (300-3400 Hz)": out_dir / "prot_phone.wav",
    }

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(protected_path), "-b:a", "128k", str(channels["Instagram / YouTube (MP3 128k)"])],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(protected_path), "-c:a", "libopus", "-b:a", "32k", str(channels["WhatsApp Voice Note (Opus 32k)"])],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(protected_path),
            "-af", "highpass=f=300,lowpass=f=3400",
            str(channels["Phone Call Line (300-3400 Hz)"]),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    results = {}
    for label, path in channels.items():
        ec_s = _cos(ec_ref, ecapa.embed_file(path))
        wl_s = _cos(wl_ref, wavlm.embed_file(path))
        cb_s = _cos(cb_ref, cloner.embed_file(path)) if is_cb and cb_ref is not None else None
        results[label] = {
            "Match %": calibrated_clone_match_pct(ec_s, wl_s, cb_s),
            "ECAPA Sim": ec_s,
        }
    return results
