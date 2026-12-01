"""End-to-End GPU Smoke Test for VoiceShield v3 (Chatterbox & F5-TTS)."""
from pathlib import Path

from voiceshield.cloner import run_cloning_attack, test_channel_survival
from voiceshield.models import synthesize_tts_wav
from voiceshield.shield import ENGINES, protect_audio

DEMO_DIR = Path(__file__).resolve().parent / "demo_outputs_v3"


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    sample_wav = DEMO_DIR / "sample_victim.wav"
    if not sample_wav.exists():
        synthesize_tts_wav(
            "Hello everyone, this is my authentic voice sample recorded to demonstrate adversarial protection against unauthorized AI voice cloning.",
            sample_wav,
            voice="en-IN-PrabhatNeural",
            sr=22050,
        )

    for eng in ENGINES:
        print(f"\n=== Testing Engine: {eng} ===")
        out_sub = DEMO_DIR / ("chatterbox" if "Chatterbox" in eng else "f5tts")
        res = protect_audio(input_path=sample_wav, out_dir=out_sub, engine=eng)
        print(
            f"Protected in {res.elapsed_sec:.1f}s | SNR={res.snr_protected_db:.2f} dB | "
            f"STOI={res.stoi_protected:.4f} | Random Match={res.random_match_pct:.0f}% vs Shield={res.protected_match_pct:.0f}%"
        )

        atk = run_cloning_attack(
            clean_ref_path=res.clean_path,
            protected_ref_path=res.protected_path,
            random_ref_path=res.random_path,
            scam_text="Hey Mom, my phone broke and I need twenty thousand rupees transferred urgently.",
            out_dir=out_sub / "clones",
            engine=eng,
        )
        print(
            f"Clones ({atk.elapsed_sec:.1f}s) -> Clean={atk.clean_match_pct:.0f}% | "
            f"Random={atk.random_match_pct:.0f}% | Protected={atk.protected_match_pct:.0f}% | {atk.verdict}"
        )
        ch = test_channel_survival(res.clean_path, res.protected_path, out_sub, engine=eng)
        for k, v in ch.items():
            print(f"  {k:<32} -> Match={v['Match %']:.0f}% (ECAPA={v['ECAPA Sim']:.3f})")


if __name__ == "__main__":
    main()
