import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch.nn.functional as F

from voiceshield.models import ModelHub, align_base_pitch_to_ref, synthesize_tts_wav


@dataclass
class CloneAttackResult:
    base_speech_path: Path
    clone_clean_path: Path
    clone_random_path: Path
    clone_protected_path: Path
    scores: Dict[str, Dict[str, float]]
    verdict: str
    elapsed_sec: float


def _cos(a, b) -> float:
    return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())


def clone_single_voice(
    ref_wav_path: str | Path,
    text: str,
    out_wav_path: str | Path,
    base_voice: str = "en-IN-PrabhatNeural",
    auto_pitch: bool = True,
) -> Path:
    """Clone a single reference voice speaking arbitrary text with optional natural F0 pitch alignment."""
    hub = ModelHub.get()
    ov = hub.openvoice
    out_wav_path = Path(out_wav_path)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)

    raw_base = out_wav_path.with_name(out_wav_path.stem + "_base.wav")
    synthesize_tts_wav(text, raw_base, voice=base_voice, sr=ov.sr)

    if auto_pitch:
        pitched_base = out_wav_path.with_name(out_wav_path.stem + "_base_f0.wav")
        src_wav = align_base_pitch_to_ref(raw_base, ref_wav_path, pitched_base, sr=ov.sr)
    else:
        src_wav = raw_base

    src_se = ov.extract_raw_se(src_wav)
    tgt_se = ov.extract_raw_se(ref_wav_path)
    return ov.convert(src_wav, src_se, tgt_se, out_wav_path, tau=0.12)


def run_cloning_attack(
    clean_ref_path: str | Path,
    protected_ref_path: str | Path,
    random_ref_path: str | Path,
    scam_text: str,
    out_dir: str | Path,
    base_voice: str = "en-IN-PrabhatNeural",
    auto_pitch: bool = True,
) -> CloneAttackResult:
    """
    Live Red-Team Zero-Shot Voice Cloning Simulation using OpenVoice V2:
    Synthesizes the attacker's scam script using Clean, Equal-SNR Random Noise, and VoiceShield Protected
    recordings (each using only its own file for pitch + tone extraction—100% realistic attacker pipeline).
    """
    t0 = time.perf_counter()
    hub = ModelHub.get()
    ov = hub.openvoice
    ecapa = hub.ecapa
    wavlm = hub.wavlm

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_base = synthesize_tts_wav(scam_text, out_dir / "base_tts.wav", voice=base_voice, sr=ov.sr)

    def _clone_one(ref_path: str | Path, tag: str) -> Path:
        if auto_pitch:
            src_wav = align_base_pitch_to_ref(raw_base, ref_path, out_dir / f"base_f0_{tag}.wav", sr=ov.sr)
        else:
            src_wav = raw_base
        src_se = ov.extract_raw_se(src_wav)
        tgt_se = ov.extract_raw_se(ref_path)
        return ov.convert(src_wav, src_se, tgt_se, out_dir / f"clone_from_{tag}.wav", tau=0.12)

    clone_clean = _clone_one(clean_ref_path, "clean")
    clone_rand = _clone_one(random_ref_path, "random")
    clone_prot = _clone_one(protected_ref_path, "protected")

    ov_ref = ov.embed_file(clean_ref_path)
    ec_ref = ecapa.embed_file(clean_ref_path)
    wl_ref = wavlm.embed_file(clean_ref_path)

    scores = {
        "OpenVoice Tone Match": {
            "clone_clean": _cos(ov_ref, ov.embed_file(clone_clean)),
            "clone_random": _cos(ov_ref, ov.embed_file(clone_rand)),
            "clone_protected": _cos(ov_ref, ov.embed_file(clone_prot)),
        },
        "ECAPA-TDNN Biometric": {
            "clone_clean": _cos(ec_ref, ecapa.embed_file(clone_clean)),
            "clone_random": _cos(ec_ref, ecapa.embed_file(clone_rand)),
            "clone_protected": _cos(ec_ref, ecapa.embed_file(clone_prot)),
        },
        "Blind WavLM-SV Judge": {
            "clone_clean": _cos(wl_ref, wavlm.embed_file(clone_clean)),
            "clone_random": _cos(wl_ref, wavlm.embed_file(clone_rand)),
            "clone_protected": _cos(wl_ref, wavlm.embed_file(clone_prot)),
        },
    }

    drop_ov = scores["OpenVoice Tone Match"]["clone_clean"] - scores["OpenVoice Tone Match"]["clone_protected"]
    drop_wl = scores["Blind WavLM-SV Judge"]["clone_clean"] - scores["Blind WavLM-SV Judge"]["clone_protected"]
    if drop_ov >= 0.25 or drop_wl >= 0.20:
        verdict = "CLONE DEFEATED — Synthesized voice identity shifted away from victim"
    elif drop_ov >= 0.12 or drop_wl >= 0.10:
        verdict = "PARTIAL PROTECTION — Noticeable voiceprint degradation (try Strong preset)"
    else:
        verdict = "LOW SHIFT — Increase protection strength preset"

    return CloneAttackResult(
        base_speech_path=raw_base,
        clone_clean_path=clone_clean,
        clone_random_path=clone_rand,
        clone_protected_path=clone_prot,
        scores=scores,
        verdict=verdict,
        elapsed_sec=time.perf_counter() - t0,
    )


def test_channel_survival(
    clean_path: str | Path,
    protected_path: str | Path,
    out_dir: str | Path,
) -> Dict[str, Dict[str, float]]:
    hub = ModelHub.get()
    ov, ecapa = hub.openvoice, hub.ecapa
    out_dir = Path(out_dir) / "channel_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    ov_ref = ov.embed_file(clean_path)
    ec_ref = ecapa.embed_file(clean_path)

    channels = {
        "Uncompressed WAV": Path(protected_path),
        "MP3 128 kbps (Social Media)": out_dir / "prot_mp3_128k.mp3",
        "Opus 32 kbps (WhatsApp)": out_dir / "prot_whatsapp.ogg",
        "Phone Bandpass (300-3400Hz)": out_dir / "prot_phone.wav",
    }

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(protected_path), "-b:a", "128k", str(channels["MP3 128 kbps (Social Media)"])],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(protected_path), "-c:a", "libopus", "-b:a", "32k", str(channels["Opus 32 kbps (WhatsApp)"])],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(protected_path),
            "-af", "highpass=f=300,lowpass=f=3400",
            str(channels["Phone Bandpass (300-3400Hz)"]),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    results = {}
    for label, path in channels.items():
        results[label] = {
            "OpenVoice Sim": _cos(ov_ref, ov.embed_file(path)),
            "ECAPA-TDNN Sim": _cos(ec_ref, ecapa.embed_file(path)),
        }
    return results
