"""VoiceShield — Interactive Web Studio (Option A Upgraded: Multi-Window Voiced Pooling + Accent & F0 Match)."""
import uuid
from pathlib import Path

import gradio as gr
import torch.nn.functional as F

from voiceshield.cloner import clone_single_voice, run_cloning_attack, test_channel_survival
from voiceshield.models import BASE_VOICES, ModelHub, synthesize_tts_wav
from voiceshield.shield import PRESETS, protect_audio

ROOT_DIR = Path(__file__).resolve().parent
RUNS_DIR = ROOT_DIR / "ui_runs"
SAMPLE_WAV = ROOT_DIR / "demo_outputs" / "sample_victim.wav"


def _ensure_sample_wav() -> str:
    if not SAMPLE_WAV.exists():
        SAMPLE_WAV.parent.mkdir(parents=True, exist_ok=True)
        synthesize_tts_wav(
            "Hello everyone, this is my authentic voice sample recorded to demonstrate adversarial protection against unauthorized AI voice cloning.",
            SAMPLE_WAV,
            voice="en-IN-PrabhatNeural",
            sr=22050,
        )
    return str(SAMPLE_WAV)


def on_protect(audio_path, preset, include_wavlm, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Please upload/record an audio clip or click 'Load Demo Voice' first.")

    run_dir = RUNS_DIR / uuid.uuid4().hex[:8]
    progress(0.05, desc="Trimming mic dead-air & building speech-envelope protection...")

    def _cb(frac, msg):
        progress(0.1 + 0.8 * frac, desc=msg)

    res = protect_audio(
        input_path=audio_path,
        out_dir=run_dir,
        preset=preset,
        include_wavlm_in_opt=include_wavlm,
        progress_cb=_cb,
    )
    progress(1.0, desc="Done!")

    rows = []
    for enc, vals in res.metrics.items():
        rows.append(f"| **{enc}** | `{vals['random']:.3f}` | **`{vals['protected']:.3f}`** |")
    table_md = (
        f"### Protection Summary (`{res.elapsed_sec:.1f}s` on CPU)\n"
        f"- **Matched Noise Level (SNR):** VoiceShield `{res.snr_protected_db:.2f} dB` vs. Random Noise `{res.snr_random_db:.2f} dB` *(identical volume)*\n"
        f"- **Human Speech Clarity (STOI, 1.0 = Perfect):** VoiceShield **`{res.stoi_protected:.4f}`**\n"
        f"- **Hidden Illusion Direction:** `{res.decoy_name}` *(your audio still sounds like YOU to humans, while tricking AI cloners)*\n\n"
        "| AI Voiceprint Scanner | Random Noise (Same SNR) | VoiceShield (Same SNR) |\n"
        "| :--- | :---: | :---: |\n" + "\n".join(rows)
    )

    state = {
        "run_dir": str(run_dir),
        "clean": str(res.clean_path),
        "protected": str(res.protected_path),
        "random": str(res.random_path),
    }
    return (
        str(res.clean_path),
        str(res.protected_path),
        str(res.random_path),
        str(res.plot_path),
        table_md,
        state,
        str(res.clean_path),
    )


def on_single_clone(target_audio, custom_text, accent_label, auto_pitch, state, progress=gr.Progress()):
    if not target_audio:
        raise gr.Error("Upload or select a voice clip to clone (or send one from Tab 1).")
    if not custom_text or not custom_text.strip():
        raise gr.Error("Type any sentence you want the AI cloner to speak.")

    hub = ModelHub.get()
    ov = hub.openvoice
    voice_id = BASE_VOICES.get(accent_label, "en-IN-PrabhatNeural")
    out_dir = RUNS_DIR / "single_clones" / uuid.uuid4().hex[:8]

    progress(0.3, desc="Synthesizing base cadence, aligning F0 pitch & cloning speaker timbre...")
    cloned_wav = clone_single_voice(
        ref_wav_path=target_audio,
        text=custom_text.strip(),
        out_wav_path=out_dir / "cloned_output.wav",
        base_voice=voice_id,
        auto_pitch=bool(auto_pitch),
    )
    progress(1.0, desc="Done!")

    ref_path = state.get("clean") if state and state.get("clean") else target_audio
    ov_sim = float(F.cosine_similarity(ov.embed_file(ref_path), ov.embed_file(cloned_wav)).item())
    ec_sim = float(F.cosine_similarity(hub.ecapa.embed_file(ref_path), hub.ecapa.embed_file(cloned_wav)).item())
    wl_sim = float(F.cosine_similarity(hub.wavlm.embed_file(ref_path), hub.wavlm.embed_file(cloned_wav)).item())
    status = "🔴 SOUNDS LIKE REAL SPEAKER (Clone Succeeded)" if (ov_sim >= 0.50 or wl_sim >= 0.72) else "🟢 IDENTITY BLOCKED (Clone Failed to Match Victim)"

    info_md = (
        f"**Result:** {status}  \n"
        f"- **OpenVoice Match:** `{ov_sim:.3f}` | **ECAPA-TDNN:** `{ec_sim:.3f}` | **Microsoft WavLM-SV Blind Judge:** **`{wl_sim:.3f}`**"
    )
    return str(cloned_wav), info_md


def _load_from_state(state, key: str):
    if not state or not state.get(key):
        raise gr.Error("Run Tab 1 ('Immunize Voice') first so that clip exists.")
    return state[key]


def on_clone_attack_all3(scam_text, accent_label, auto_pitch, state, progress=gr.Progress()):
    if not state or not state.get("protected"):
        raise gr.Error("Run Tab 1 ('Immunize Voice') first so we have Original, Random, and Protected clips.")
    if not scam_text or not scam_text.strip():
        raise gr.Error("Type any sentence you want the cloner to speak.")

    voice_id = BASE_VOICES.get(accent_label, "en-IN-PrabhatNeural")
    progress(0.15, desc="Synthesizing, aligning pitch & cloning all 3 clips with OpenVoice V2...")
    atk = run_cloning_attack(
        clean_ref_path=state["clean"],
        protected_ref_path=state["protected"],
        random_ref_path=state["random"],
        scam_text=scam_text.strip(),
        out_dir=Path(state["run_dir"]) / f"clones_{uuid.uuid4().hex[:4]}",
        base_voice=voice_id,
        auto_pitch=bool(auto_pitch),
    )
    progress(1.0, desc="Verification complete!")

    def _badge(judge: str, val: float) -> str:
        thresh = 0.72 if "WavLM" in judge else (0.50 if "OpenVoice" in judge else 0.25)
        return f"`{val:.3f}` {'🔴 CLONED' if val >= thresh else '🟢 BLOCKED'}"

    rows = []
    for judge, vals in atk.scores.items():
        rows.append(
            f"| **{judge}** | {_badge(judge, vals['clone_clean'])} | "
            f"{_badge(judge, vals['clone_random'])} | {_badge(judge, vals['clone_protected'])} |"
        )

    report_md = (
        f"### Verdict: **{atk.verdict}** (`{atk.elapsed_sec:.1f}s`)\n"
        "| Voice Verifier (Compared Against Your Real Original Voice) | Clone(Original) | Clone(Random Noise) | Clone(VoiceShield) |\n"
        "| :--- | :---: | :---: | :---: |\n" + "\n".join(rows)
    )
    return (
        str(atk.clone_clean_path),
        str(atk.clone_random_path),
        str(atk.clone_protected_path),
        report_md,
    )


def on_channel_test(state, progress=gr.Progress()):
    if not state or not state.get("protected"):
        raise gr.Error("Run Tab 1 ('Immunize Voice') first.")
    progress(0.2, desc="Encoding MP3 128k, WhatsApp Opus 32k, and Telephone Bandpass via ffmpeg...")
    ch = test_channel_survival(state["clean"], state["protected"], Path(state["run_dir"]))
    progress(1.0, desc="Done!")

    rows = []
    for name, vals in ch.items():
        rows.append(f"| **{name}** | `{vals['OpenVoice Sim']:.3f}` | `{vals['ECAPA-TDNN Sim']:.3f}` |")
    return (
        "### Real-World Channel Survival (Lower Similarity = Protection Survived Compression)\n"
        "| Simulated Platform / Channel | OpenVoice V2 Sim | ECAPA-TDNN Sim |\n"
        "| :--- | :---: | :---: |\n" + "\n".join(rows)
    )


with gr.Blocks(title="VoiceShield — Anti-Voice-Cloning Security Studio") as demo:
    run_state = gr.State({})

    gr.Markdown(
        "# VoiceShield — Adversarial Voice-Cloning Defense Studio\n"
        "**Step 1:** Protect your voice recording in Tab 1 (auto-trims mic dead-air, preserves clarity, hides anti-cloning signal).  \n"
        "**Step 2:** Clone Original vs. Protected in Tab 2 with **South Asian / Pakistani accent cadence + auto-pitch alignment**!"
    )

    with gr.Tabs():
        # TAB 1: Path A
        with gr.Tab("1. Protect Your Voice (Path A)"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_audio = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Input Voice (Upload WAV/MP3 or Record 5–10s)",
                    )
                    load_demo_btn = gr.Button("Load Built-in Demo Voice", variant="secondary")
                    preset_dd = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value="Balanced (Recommended, 24 dB SNR)",
                        label="Protection Preset (SNR Budget)",
                    )
                    wavlm_chk = gr.Checkbox(
                        value=False,
                        label="Include WavLM-SV inside optimizer (unchecked = keep WavLM 100% blind judge)",
                    )
                    protect_btn = gr.Button("Immunize Voice (Path A)", variant="primary")

                with gr.Column(scale=2):
                    with gr.Row():
                        out_clean = gr.Audio(label="1. Original Clean Voice (Silence-Trimmed)", interactive=False)
                        out_prot = gr.Audio(label="2. VoiceShield Protected (Download & Share This!)", interactive=False)
                        out_rand = gr.Audio(label="3. Random Noise Control (Exact Same SNR)", interactive=False)
                    summary_md = gr.Markdown("*Run immunization to compare human clarity and voiceprint disruption.*")
                    diag_img = gr.Image(label="Spectrogram, Perturbation Map & Similarity Proof", type="filepath")

        # TAB 2: Path B
        with gr.Tab("2. Live Attacker Voice Cloner (OpenVoice V2)"):
            gr.Markdown(
                "### Test Like a Real Attacker: Choose ANY Voice File + Type ANY Sentence\n"
                "Select the closest regional speaking accent below + **Auto-Match Pitch (`F0`)** so the cloner matches your natural vocal register."
            )
            with gr.Row():
                custom_text_tb = gr.Textbox(
                    value="",
                    placeholder="Type ANY sentence here for the AI cloner to speak...",
                    label="Type Any Text for the Cloner to Speak",
                    lines=2,
                    scale=2,
                )
                with gr.Column(scale=1):
                    accent_dd = gr.Dropdown(
                        choices=list(BASE_VOICES.keys()),
                        value="South Asian English — Natural Match (Prabhat)",
                        label="Base Speaking Accent / Cadence",
                    )
                    pitch_chk = gr.Checkbox(value=True, label="Auto-Match Speaker Pitch (F0)")

            with gr.Row():
                with gr.Column(scale=1):
                    single_ref_audio = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Voice File Given to Attacker's Cloner (Upload Any WAV or Pick From Tab 1 Below)",
                    )
                    with gr.Row():
                        use_orig_btn = gr.Button("Use Tab 1 Original Voice", size="sm")
                        use_prot_btn = gr.Button("Use Tab 1 Protected Voice", size="sm")
                    single_clone_btn = gr.Button("Clone This Single Voice File", variant="primary")
                with gr.Column(scale=1):
                    single_clone_out = gr.Audio(label="Cloned Output Audio", interactive=False)
                    single_clone_md = gr.Markdown("*Upload/pick a voice clip, type any sentence above, and click Clone.*")

            gr.Markdown("---\n### Or Compare All 3 Clips from Tab 1 at Once (Using Your Typed Sentence & Accent Above)")
            clone_all_btn = gr.Button("Clone All 3 Side-by-Side (Original vs. Random Noise vs. Protected)", variant="secondary")
            with gr.Row():
                c_clean_aud = gr.Audio(label="Clone from Original Voice", interactive=False)
                c_rand_aud = gr.Audio(label="Clone from Random Noise (Control)", interactive=False)
                c_prot_aud = gr.Audio(label="Clone from VoiceShield Protected", interactive=False)
            clone_report_md = gr.Markdown("")

        # TAB 3: Real-World Channel Survival
        with gr.Tab("3. Real-World Compression & Channel Survival"):
            gr.Markdown(
                "Tests whether VoiceShield survives realistic platform re-encoding (`MP3 128k` social media, "
                "`Opus 32k` WhatsApp voice notes, and `300–3400 Hz` telephone bandpass filtering)."
            )
            ch_btn = gr.Button("Run Channel Survival Stress Test", variant="primary")
            ch_md = gr.Markdown("*Click above after protecting an audio clip in Tab 1.*")

    load_demo_btn.click(fn=_ensure_sample_wav, outputs=in_audio)
    protect_btn.click(
        fn=on_protect,
        inputs=[in_audio, preset_dd, wavlm_chk],
        outputs=[out_clean, out_prot, out_rand, diag_img, summary_md, run_state, single_ref_audio],
    )
    use_orig_btn.click(fn=lambda s: _load_from_state(s, "clean"), inputs=[run_state], outputs=single_ref_audio)
    use_prot_btn.click(fn=lambda s: _load_from_state(s, "protected"), inputs=[run_state], outputs=single_ref_audio)
    single_clone_btn.click(
        fn=on_single_clone,
        inputs=[single_ref_audio, custom_text_tb, accent_dd, pitch_chk, run_state],
        outputs=[single_clone_out, single_clone_md],
    )
    clone_all_btn.click(
        fn=on_clone_attack_all3,
        inputs=[custom_text_tb, accent_dd, pitch_chk, run_state],
        outputs=[c_clean_aud, c_rand_aud, c_prot_aud, clone_report_md],
    )
    ch_btn.click(fn=on_channel_test, inputs=[run_state], outputs=ch_md)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
