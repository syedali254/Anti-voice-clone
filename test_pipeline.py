"""End-to-End Smoke Test for VoiceShield (Path A Protector + Path B Cloner & Channel Stress Test)."""
from pathlib import Path

from voiceshield.cloner import run_cloning_attack, test_channel_survival
from voiceshield.models import synthesize_tts_wav
from voiceshield.shield import protect_audio

DEMO_DIR = Path(__file__).resolve().parent / "demo_outputs"


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    sample_wav = DEMO_DIR / "sample_victim.wav"

    # Generate a crisp, natural test voice clip (human-like neural voice) if not present
    if not sample_wav.exists():
        print("[0/3] Generating realistic 6-second test voice clip...")
        synthesize_tts_wav(
            "Hello everyone, this is my authentic voice sample recorded to demonstrate adversarial protection against unauthorized AI voice cloning.",
            sample_wav,
            voice="en-US-EricNeural",
            sr=22050,
        )

    print("\n[1/3] Running Path A: VoiceShield Protection + Equal-SNR Random Noise Baseline...")
    res = protect_audio(
        input_path=sample_wav,
        out_dir=DEMO_DIR,
        preset="Balanced (Recommended, 24 dB SNR)",
    )
    print(f"Done in {res.elapsed_sec:.1f}s | Opposite Decoy Anchor Selected: {res.decoy_name}")
    print(f"SNR  -> VoiceShield: {res.snr_protected_db:.2f} dB | Random Noise: {res.snr_random_db:.2f} dB (EXACT MATCH)")
    print(f"STOI -> VoiceShield: {res.stoi_protected:.4f}    | Random Noise: {res.stoi_random:.4f} (Higher = Clearer)")
    print("\n--- Voiceprint Similarity to Original (Saved Disk WAVs; Lower = Safer) ---")
    print(f"{'Encoder':<26} | {'Random Noise':>14} | {'VoiceShield':>14}")
    print("-" * 60)
    for enc, vals in res.metrics.items():
        print(f"{enc:<26} | {vals['random']:>14.3f} | {vals['protected']:>14.3f}")

    print("\n[2/3] Running Path B: Live Red-Team Zero-Shot Cloning Attack (OpenVoice V2)...")
    scam_text = "Hey Mom, my phone just broke and I need twenty thousand rupees transferred urgently to this account."
    atk = run_cloning_attack(
        clean_ref_path=res.clean_path,
        protected_ref_path=res.protected_path,
        random_ref_path=res.random_path,
        scam_text=scam_text,
        out_dir=DEMO_DIR,
    )
    print(f"Cloned in {atk.elapsed_sec:.1f}s | Verdict: {atk.verdict}")
    print(f"\n{'Verifier (vs. Real Victim)':<26} | {'Clone(Clean)':>12} | {'Clone(Random)':>13} | {'Clone(Protected)':>16}")
    print("-" * 76)
    for judge, vals in atk.scores.items():
        print(
            f"{judge:<26} | {vals['clone_clean']:>12.3f} | {vals['clone_random']:>13.3f} | {vals['clone_protected']:>16.3f}"
        )

    print("\n[3/3] Running Real-World Channel Survival Test (MP3 128k / WhatsApp Opus 32k / Phone Bandpass)...")
    ch = test_channel_survival(res.clean_path, res.protected_path, DEMO_DIR)
    print(f"{'Channel Distortion':<30} | {'OpenVoice Sim':>13} | {'ECAPA-TDNN Sim':>14}")
    print("-" * 64)
    for cname, vals in ch.items():
        print(f"{cname:<30} | {vals['OpenVoice Sim']:>13.3f} | {vals['ECAPA-TDNN Sim']:>14.3f}")

    print(f"\nAll outputs saved to: {DEMO_DIR}")


if __name__ == "__main__":
    main()
