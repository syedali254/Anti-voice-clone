import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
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


def _get_active_cloner(engine: str):
    hub = ModelHub.get()
    from voiceshield.chatterbox_engine import get_chatterbox, unload_chatterbox
    from voiceshield.f5_engine import get_f5tts, unload_f5tts

    if "Chatterbox" in engine:
        unload_f5tts()
        return get_chatterbox(device=hub.device), "Chatterbox Speaker"
    unload_chatterbox()
    return get_f5tts(device=hub.device), "F5-TTS Timbre"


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
    """Return (calibrated Identity Match %, raw per-model cosine dictionary)."""
    hub = ModelHub.get()
    cloner, prim_name = _get_active_cloner(engine)

    pr_sim = _cos(cloner.embed_file(victim_clean_path), cloner.embed_file(cloned_wav_path))
    ec_sim = _cos(hub.ecapa.embed_file(victim_clean_path), hub.ecapa.embed_file(cloned_wav_path))
    wl_sim = _cos(hub.wavlm.embed_file(victim_clean_path), hub.wavlm.embed_file(cloned_wav_path))

    # Weighted identity score across independent speaker verification architectures
    weighted = 0.40 * wl_sim + 0.35 * ec_sim + 0.25 * pr_sim
    pct = cosine_to_match_pct(weighted, floor=0.18, ceil=0.76)
    return pct, {prim_name: pr_sim, "ECAPA-TDNN": ec_sim, "Microsoft WavLM-SV": wl_sim}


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
    cloner, prim_label = _get_active_cloner(engine)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clone_clean = cloner.clone_from_file(clean_ref_path, scam_text, out_dir / "clone_from_clean.wav")
    clone_rand = cloner.clone_from_file(random_ref_path, scam_text, out_dir / "clone_from_random.wav")
    clone_prot = cloner.clone_from_file(protected_ref_path, scam_text, out_dir / "clone_from_protected.wav")

    pr_ref = cloner.embed_file(clean_ref_path)
    ec_ref = ecapa.embed_file(clean_ref_path)
    wl_ref = wavlm.embed_file(clean_ref_path)

    scores = {
        prim_label: {
            "clone_clean": _cos(pr_ref, cloner.embed_file(clone_clean)),
            "clone_random": _cos(pr_ref, cloner.embed_file(clone_rand)),
            "clone_protected": _cos(pr_ref, cloner.embed_file(clone_prot)),
        },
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

    def _pct_for(col: str) -> float:
        w = (
            0.40 * scores["Microsoft WavLM-SV"][col]
            + 0.35 * scores["ECAPA-TDNN"][col]
            + 0.25 * scores[prim_label][col]
        )
        return cosine_to_match_pct(w, floor=0.18, ceil=0.76)

    clean_pct = _pct_for("clone_clean")
    rand_pct = _pct_for("clone_random")
    prot_pct = _pct_for("clone_protected")

    if clean_pct - prot_pct >= 22.0 or prot_pct < 45.0:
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
    cloner, _ = _get_active_cloner(engine)

    out_dir = Path(out_dir) / "channel_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    pr_ref = cloner.embed_file(clean_path)
    ec_ref = ecapa.embed_file(clean_path)
    wl_ref = wavlm.embed_file(clean_path)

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
        w = (
            0.40 * _cos(wl_ref, wavlm.embed_file(path))
            + 0.35 * _cos(ec_ref, ecapa.embed_file(path))
            + 0.25 * _cos(pr_ref, cloner.embed_file(path))
        )
        results[label] = {
            "Match %": cosine_to_match_pct(w),
            "ECAPA Sim": _cos(ec_ref, ecapa.embed_file(path)),
        }
    return results
