"""VoiceShield v3 — Final Sleek Adversarial Voice-Cloning Protection Studio (Chatterbox + F5-TTS GPU Edition)."""
import argparse
import inspect
import os
import uuid
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf
import torch

from voiceshield.cloner import (
    clone_single_voice,
    grade_clone_against_victim,
    run_cloning_attack,
    test_channel_survival,
)
from voiceshield.models import load_wav_mono, synthesize_tts_wav
from voiceshield.shield import ENGINES, PRESETS, protect_audio

ROOT_DIR = Path(__file__).resolve().parent
RUNS_DIR = ROOT_DIR / "ui_runs"
SAMPLE_WAV = ROOT_DIR / "demo_outputs" / "sample_victim.wav"

CUSTOM_CSS = """
.status-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
}
.verdict-pass {
    color: #10b981;
    font-weight: 700;
}
.verdict-fail {
    color: #ef4444;
    font-weight: 700;
}
"""


def _hw_badge() -> str:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        return f"⚡ **Hardware Acceleration Active:** `{gpu_name} (CUDA)`"
    return "💻 **Hardware Mode:** `CPU` *(Use `VoiceShield_Colab_GPU.ipynb` on T4 GPU for 4–8s execution)*"


def _wav_tuple(path: str | Path):
    """Return (sr, int16_array) so Gradio compresses playback to lightweight MP3 (~12x smaller over cloud tunnels)."""
    data, sr = sf.read(str(path), dtype="int16")
    return (int(sr), np.ascontiguousarray(data))


def _describe_audio(audio_path) -> str:
    """Instant server-side confirmation so the user never wonders if an upload succeeded."""
    if not audio_path:
        return "*No audio loaded yet — upload an MP3/WAV (6–10s recommended) or record with your mic.*"
    p = Path(str(audio_path))
    if not p.exists():
        return "*Uploading audio...*"
    size_kb = p.stat().st_size / 1024.0
    dur = None
    try:
        info = sf.info(str(p))
        dur = float(info.duration)
    except Exception:
        try:
            wav = load_wav_mono(p, target_sr=16000)
            dur = float(wav.shape[-1]) / 16000.0
        except Exception:
            dur = None
    if dur is not None:
        tip = (
            " *(Tip: 6–10s clips upload & process fastest!)*"
            if dur > 15.0
            else ""
        )
        return f"✅ **Audio Ready:** `{p.name}` (`{dur:.1f}s`, `{size_kb:.0f} KB`) — ready to run!{tip}"
    return f"✅ **Audio Ready:** `{p.name}` (`{size_kb:.0f} KB`) — ready to run!"


def _ensure_sample_wav() -> str:
    if not SAMPLE_WAV.exists():
        SAMPLE_WAV.parent.mkdir(parents=True, exist_ok=True)
        synthesize_tts_wav(
            "Hello everyone, this is my authentic voice sample recorded to demonstrate proactive protection against unauthorized AI voice cloning.",
            SAMPLE_WAV,
            voice="en-IN-PrabhatNeural",
            sr=22050,
        )
    return str(SAMPLE_WAV)


def on_protect(audio_path, engine, preset, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Please record 6–10 seconds of clear speech or upload an audio file first.")

    run_dir = RUNS_DIR / uuid.uuid4().hex[:8]
    eng_short = engine.split("(")[0].strip()
    progress(0.06, desc=f"Initializing {eng_short} shield pipeline...")

    def _cb(frac, msg):
        progress(0.10 + 0.85 * frac, desc=msg)

    res = protect_audio(
        input_path=audio_path,
        out_dir=run_dir,
        engine=engine,
        preset=preset,
        progress_cb=_cb,
    )
    progress(1.0, desc="Protection complete!")

    clarity_pct = min(99.5, res.stoi_protected * 100.0)
    clean_banner_md = (
        f"### ✅ Voice Protection Active (`{res.elapsed_sec:.1f}s`)\n"
        f"- **Human Speech Clarity:** **`{clarity_pct:.1f}%`** *(speech remains natural & clear; silent pauses gated)*\n"
        f"- **Random Noise Control (Same `{res.snr_random_db:.1f} dB` Volume):** AI still matches **`{res.random_match_pct:.0f}%`** of your voice ❌ *(Random noise fails)*\n"
        f"- **VoiceShield Protected (Same `{res.snr_protected_db:.1f} dB` Volume):** AI voiceprint match dropped to **`{res.protected_match_pct:.0f}%`** ✅ *(Scrambled)*"
    )

    tech_rows = [
        f"| **{enc}** | `{vals['random']:.3f}` | **`{vals['protected']:.3f}`** |"
        for enc, vals in res.metrics.items()
    ]
    tech_md = (
        f"**Signal-to-Noise Ratio (SNR):** VoiceShield `{res.snr_protected_db:.2f} dB` | Random Control `{res.snr_random_db:.2f} dB`  \n"
        f"**Objective Speech Intelligibility (STOI):** VoiceShield `{res.stoi_protected:.4f}` | Random Control `{res.stoi_random:.4f}`\n\n"
        "| Internal Neural Scanner | Random Noise (Cosine) | VoiceShield (Cosine) |\n"
        "| :--- | :---: | :---: |\n" + "\n".join(tech_rows)
    )

    state = {
        "engine": engine,
        "run_dir": str(run_dir),
        "clean": str(res.clean_path),
        "protected": str(res.protected_path),
        "random": str(res.random_path),
    }
    return (
        _wav_tuple(res.clean_path),
        _wav_tuple(res.protected_path),
        _wav_tuple(res.random_path),
        clean_banner_md,
        str(res.plot_path),
        tech_md,
        state,
    )


def _load_from_state(state, key: str):
    if not state or not state.get(key):
        raise gr.Error("Protect a voice clip in Tab 1 first.")
    return state[key]


def on_single_clone(target_audio, custom_text, engine, state, progress=gr.Progress()):
    if not target_audio:
        raise gr.Error("Upload a voice file or click 'Load Original / Load Protected' from Tab 1.")
    if not custom_text or not custom_text.strip():
        raise gr.Error("Type any sentence for the AI cloner to speak.")

    eng_short = engine.split("(")[0].strip()
    out_dir = RUNS_DIR / "single_clones" / uuid.uuid4().hex[:8]
    progress(0.25, desc=f"Synthesizing speech with {eng_short}...")

    cloned_wav = clone_single_voice(
        ref_wav_path=target_audio,
        text=custom_text.strip(),
        out_wav_path=out_dir / "cloned_output.wav",
        engine=engine,
    )
    progress(0.85, desc="Evaluating biometric voice match...")

    victim_ref = state.get("clean") if state and state.get("clean") else target_audio
    match_pct, raw_scores = grade_clone_against_victim(victim_ref, cloned_wav, engine=engine)
    progress(1.0, desc="Done!")

    if match_pct >= 48.0:
        badge = f"🔴 **VOICE CLONED** — `{match_pct:.0f}%` Identity Match to Original Speaker"
    else:
        badge = f"🟢 **CLONE BLOCKED** — Only `{match_pct:.0f}%` Match *(Synthesized a Different Speaker)*"

    return _wav_tuple(cloned_wav), badge


def on_clone_attack_all3(scam_text, engine, state, progress=gr.Progress()):
    if not state or not state.get("protected"):
        raise gr.Error("Protect a voice clip in Tab 1 first so Original, Random, and Protected files exist.")
    if not scam_text or not scam_text.strip():
        raise gr.Error("Type any sentence for the AI cloner to speak.")

    eng_short = engine.split("(")[0].strip()
    progress(0.15, desc=f"Cloning Original, Random Noise, and Protected clips with {eng_short}...")
    atk = run_cloning_attack(
        clean_ref_path=state["clean"],
        protected_ref_path=state["protected"],
        random_ref_path=state["random"],
        scam_text=scam_text.strip(),
        out_dir=Path(state["run_dir"]) / f"clones_{uuid.uuid4().hex[:4]}",
        engine=engine,
    )
    progress(1.0, desc="Comparison complete!")

    def _status_pill(pct: float) -> str:
        return f"**`{pct:.0f}%` Match** 🔴 *Voice Cloned*" if pct >= 50.0 else f"**`{pct:.0f}%` Match** 🟢 *Blocked (Different Voice)*"

    main_summary_md = (
        f"### 🛡️ {atk.verdict} (`{atk.elapsed_sec:.1f}s` via `{eng_short}`)\n\n"
        "| Cloned Audio Source | Speaker Match to Your Real Voice |\n"
        "| :--- | :--- |\n"
        f"| **1. Clone from Unprotected Original** | {_status_pill(atk.clean_match_pct)} |\n"
        f"| **2. Clone from Random Noise (Same Volume)** | {_status_pill(atk.random_match_pct)} |\n"
        f"| **3. Clone from VoiceShield Protected** | {_status_pill(atk.protected_match_pct)} |"
    )

    raw_rows = [
        f"| **{judge}** | `{vals['clone_clean']:.3f}` | `{vals['clone_random']:.3f}` | **`{vals['clone_protected']:.3f}`** |"
        for judge, vals in atk.scores.items()
    ]
    raw_md = (
        "| Biometric Verifier Model | Clone(Original) | Clone(Random Noise) | Clone(VoiceShield) |\n"
        "| :--- | :---: | :---: | :---: |\n" + "\n".join(raw_rows)
    )

    return (
        _wav_tuple(atk.clone_clean_path),
        _wav_tuple(atk.clone_random_path),
        _wav_tuple(atk.clone_protected_path),
        main_summary_md,
        raw_md,
    )


def on_channel_test(engine, state, progress=gr.Progress()):
    if not state or not state.get("protected"):
        raise gr.Error("Protect a voice clip in Tab 1 first.")
    active_engine = state.get("engine") or engine
    progress(0.2, desc="Simulating WhatsApp Opus, Social Media MP3, and Telephone re-encoding...")
    ch = test_channel_survival(state["clean"], state["protected"], Path(state["run_dir"]), engine=active_engine)
    progress(1.0, desc="Done!")

    rows = [
        f"| **{name}** | **`{vals['Match %']:.0f}%`** | `{vals['ECAPA Sim']:.3f}` |"
        for name, vals in ch.items()
    ]
    return (
        "### Real-World Platform Compression Survival *(Lower Match % = Protection Survived)*\n"
        "| Platform / Channel Simulation | Remaining Voice Match % | Raw ECAPA Cosine |\n"
        "| :--- | :---: | :---: |\n" + "\n".join(rows)
    )


with gr.Blocks(title="VoiceShield — AI Voice-Cloning Defense Studio") as demo:
    run_state = gr.State({})

    gr.Markdown(
        "# 🛡️ VoiceShield — Proactive Defense Against AI Voice Cloning\n"
        f"{_hw_badge()}  \n"
        "Injects speech-masked adversarial perturbations into personal recordings so humans still recognize your natural speech, "
        "while zero-shot AI cloners (**Resemble AI Chatterbox** & **F5-TTS**) fail to replicate your identity."
    )

    engine_dd = gr.Dropdown(
        choices=ENGINES,
        value=ENGINES[0],
        label="Target AI Voice-Cloning Engine",
    )

    with gr.Tabs():
        # TAB 1: Clean, Intuitive Protection View
        with gr.Tab("1. Protect Voice Audio"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_audio = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Your Voice Recording (6–10 Seconds Recommended)",
                    )
                    in_status_md = gr.Markdown(
                        "*No audio loaded yet — upload an MP3/WAV (6–10s recommended) or record with your mic.*"
                    )
                    load_demo_btn = gr.Button("Load Sample Voice", variant="secondary", size="sm")
                    preset_dd = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value="Balanced (20.5 dB — Recommended)",
                        label="Protection Strength",
                    )
                    protect_btn = gr.Button("🛡️ Protect My Voice", variant="primary")

                with gr.Column(scale=2):
                    with gr.Row():
                        out_clean = gr.Audio(label="1. Original Voice", interactive=False, format="mp3")
                        out_prot = gr.Audio(label="2. VoiceShield Protected (Safe to Share)", interactive=False, format="mp3")
                        out_rand = gr.Audio(label="3. Same-Volume Random Noise (Control)", interactive=False, format="mp3")
                    summary_md = gr.Markdown("*Upload or record 6–10s of speech, then click **Protect My Voice**.*")

                    with gr.Accordion("📊 Show Frequency Spectrograms & Technical Metrics (Optional)", open=False):
                        diag_img = gr.Image(label="Acoustic Spectrogram & Perturbation Proof", type="filepath")
                        tech_table_md = gr.Markdown("")

        # TAB 2: Clean, Intuitive Live Voice Cloner
        with gr.Tab("2. Test AI Voice Cloner"):
            gr.Markdown(
                "### Simulate an Attacker Trying to Clone Your Voice\n"
                "Type **any custom sentence** below and test what the AI cloner produces from your **Unprotected** vs. **Protected** audio."
            )
            custom_text_tb = gr.Textbox(
                value="",
                placeholder="Type any sentence for the AI cloner to speak (e.g., 'Hey Mom, my phone broke and I need money transferred urgently.')",
                label="Sentence for the AI Cloner to Speak",
                lines=2,
            )

            with gr.Row():
                c_clean_aud = gr.Audio(label="1. Clone from Unprotected Original", interactive=False, format="mp3")
                c_rand_aud = gr.Audio(label="2. Clone from Random Noise (Control)", interactive=False, format="mp3")
                c_prot_aud = gr.Audio(label="3. Clone from VoiceShield Protected", interactive=False, format="mp3")

            clone_all_btn = gr.Button("🎭 Clone & Compare All 3 Side-by-Side", variant="primary")
            clone_summary_md = gr.Markdown("*Protect a voice clip in Tab 1, type any sentence above, and click **Clone & Compare All 3**.*")

            with gr.Accordion("🎯 Test Single Audio File Directly (Upload Any WAV or Pick One)", open=False):
                with gr.Row():
                    with gr.Column(scale=1):
                        single_ref_audio = gr.Audio(
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="Single Voice File to Clone",
                        )
                        single_status_md = gr.Markdown(
                            "*Upload any clip or click a Load button below.*"
                        )
                        with gr.Row():
                            use_orig_btn = gr.Button("Load Tab 1 Original", size="sm")
                            use_prot_btn = gr.Button("Load Tab 1 Protected", size="sm")
                        single_clone_btn = gr.Button("Clone Single File", variant="secondary")
                    with gr.Column(scale=1):
                        single_clone_out = gr.Audio(label="Single Cloned Output", interactive=False, format="mp3")
                        single_clone_md = gr.Markdown("")

            with gr.Accordion("🔬 Show Raw Biometric Verifier Scores & WhatsApp/MP3 Compression Test (Optional)", open=False):
                raw_clone_md = gr.Markdown("*Run the 3-way clone comparison above to view raw model cosine scores.*")
                ch_btn = gr.Button("Run WhatsApp / Instagram / Phone Compression Stress Test", variant="secondary", size="sm")
                ch_md = gr.Markdown("")

    in_audio.change(fn=_describe_audio, inputs=[in_audio], outputs=[in_status_md])
    single_ref_audio.change(fn=_describe_audio, inputs=[single_ref_audio], outputs=[single_status_md])
    load_demo_btn.click(fn=lambda: None, outputs=in_audio).then(fn=_ensure_sample_wav, outputs=in_audio)
    protect_btn.click(
        fn=on_protect,
        inputs=[in_audio, engine_dd, preset_dd],
        outputs=[out_clean, out_prot, out_rand, summary_md, diag_img, tech_table_md, run_state],
    )
    use_orig_btn.click(fn=lambda: None, outputs=single_ref_audio).then(
        fn=lambda s: _load_from_state(s, "clean"), inputs=[run_state], outputs=single_ref_audio
    )
    use_prot_btn.click(fn=lambda: None, outputs=single_ref_audio).then(
        fn=lambda s: _load_from_state(s, "protected"), inputs=[run_state], outputs=single_ref_audio
    )
    single_clone_btn.click(
        fn=on_single_clone,
        inputs=[single_ref_audio, custom_text_tb, engine_dd, run_state],
        outputs=[single_clone_out, single_clone_md],
    )
    clone_all_btn.click(
        fn=on_clone_attack_all3,
        inputs=[custom_text_tb, engine_dd, run_state],
        outputs=[c_clean_aud, c_rand_aud, c_prot_aud, clone_summary_md, raw_clone_md],
    )
    ch_btn.click(fn=on_channel_test, inputs=[engine_dd, run_state], outputs=ch_md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create a public gradio.live link (auto-enabled on Colab)")
    parser.add_argument("--no-share", action="store_true", help="Disable gradio.live share link (use local/Cloudflare tunnel)")
    parser.add_argument("--port", type=int, default=7860)
    args, _ = parser.parse_known_args()

    is_cloud = any(k in os.environ for k in ("COLAB_GPU", "COLAB_RELEASE_TAG", "KAGGLE_KERNEL_RUN_TYPE"))
    use_share = False if args.no_share else (args.share or is_cloud)
    host = "0.0.0.0" if (use_share or is_cloud) else "127.0.0.1"
    launch_kwargs = dict(server_name=host, server_port=args.port, share=use_share, css=CUSTOM_CSS)
    launch_sig = inspect.signature(demo.launch).parameters
    if "strict_cors" in launch_sig:
        launch_kwargs["strict_cors"] = False
    if "ssr_mode" in launch_sig:
        launch_kwargs["ssr_mode"] = False
    demo.launch(**launch_kwargs)
