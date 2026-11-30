"""VoiceShield v2 — Final Demo-Ready Adversarial Voice-Cloning Protection Studio (XTTS-v2 Ditto + OpenVoice V2)."""
import uuid
from pathlib import Path

import gradio as gr
import torch.nn.functional as F

from voiceshield.cloner import clone_single_voice, run_cloning_attack, test_channel_survival
from voiceshield.models import BASE_VOICES, ModelHub, synthesize_tts_wav
from voiceshield.shield import ENGINES, PRESETS, protect_audio

ROOT_DIR = Path(__file__).resolve().parent
RUNS_DIR = ROOT_DIR / "ui_runs"
SAMPLE_WAV = ROOT_DIR / "demo_outputs" / "sample_victim.wav"

XTTS_LANGUAGES = {
    "English (en)": "en",
    "Hindi / Urdu-like (hi)": "hi",
    "Arabic (ar)": "ar",
    "Spanish (es)": "es",
    "French (fr)": "fr",
    "German (de)": "de",
}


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


def on_protect(audio_path, engine, preset, include_wavlm, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Please upload/record a 6–10 second voice clip or click 'Load Built-in Demo Voice' first.")

    run_dir = RUNS_DIR / uuid.uuid4().hex[:8]
    progress(0.05, desc=f"Loading {engine.split(' ')[0]} & analyzing speech envelope...")

    def _cb(frac, msg):
        progress(0.1 + 0.85 * frac, desc=msg)

    res = protect_audio(
        input_path=audio_path,
        out_dir=run_dir,
        engine=engine,
        preset=preset,
        include_wavlm_in_opt=include_wavlm,
        progress_cb=_cb,
    )
    progress(1.0, desc="Done!")

    rows = []
    for enc, vals in res.metrics.items():
        rows.append(f"| **{enc}** | `{vals['random']:.3f}` | **`{vals['protected']:.3f}`** |")
    table_md = (
        f"### Protection Summary — `{engine.split('(')[0].strip()}` (`{res.elapsed_sec:.1f}s` on CPU)\n"
        f"- **Exact Matched Noise Budget (SNR):** VoiceShield `{res.snr_protected_db:.2f} dB` vs. Random Noise `{res.snr_random_db:.2f} dB` *(identical volume)*\n"
        f"- **Human Speech Clarity (STOI, 1.0 = Perfect):** VoiceShield **`{res.stoi_protected:.4f}`** *(velvety low-pass + silence-gated)*\n"
        f"- **Hidden Decoy Illusion Target:** `{res.decoy_name}` *(sounds natural like YOU to humans, tricks AI cloners into a different speaker)*\n\n"
        "| AI Voiceprint Scanner (Disk WAV) | Random Noise (Same SNR) | VoiceShield (Same SNR) |\n"
        "| :--- | :---: | :---: |\n" + "\n".join(rows)
    )

    state = {
        "engine": engine,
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


def on_single_clone(target_audio, custom_text, engine, xtts_lang, ov_accent, ov_pitch, state, progress=gr.Progress()):
    if not target_audio:
        raise gr.Error("Upload or pick a voice file to clone (or click 'Use Tab 1 Original / Protected Voice').")
    if not custom_text or not custom_text.strip():
        raise gr.Error("Type any sentence you want the AI voice cloner to speak.")

    use_xtts = "XTTS" in engine
    hub = ModelHub.get()
    lang_code = XTTS_LANGUAGES.get(xtts_lang, "en")
    voice_id = BASE_VOICES.get(ov_accent, "en-IN-PrabhatNeural")
    out_dir = RUNS_DIR / "single_clones" / uuid.uuid4().hex[:8]

    progress(0.25, desc=f"Running real {engine.split(' ')[0]} zero-shot voice cloner on your custom text...")
    cloned_wav = clone_single_voice(
        ref_wav_path=target_audio,
        text=custom_text.strip(),
        out_wav_path=out_dir / "cloned_output.wav",
        engine=engine,
        base_voice=voice_id,
        auto_pitch=bool(ov_pitch),
        language=lang_code,
    )
    progress(1.0, desc="Done!")

    ref_path = state.get("clean") if state and state.get("clean") else target_audio
    if use_xtts:
        from voiceshield.xtts_engine import get_xtts

        primary = get_xtts()
        prim_name = "XTTS-v2 Speaker"
        prim_thresh = 0.25
    else:
        primary = hub.openvoice
        prim_name = "OpenVoice Match"
        prim_thresh = 0.50

    pr_sim = float(F.cosine_similarity(primary.embed_file(ref_path), primary.embed_file(cloned_wav)).item())
    ec_sim = float(F.cosine_similarity(hub.ecapa.embed_file(ref_path), hub.ecapa.embed_file(cloned_wav)).item())
    wl_sim = float(F.cosine_similarity(hub.wavlm.embed_file(ref_path), hub.wavlm.embed_file(cloned_wav)).item())
    breached = (pr_sim >= prim_thresh) or (wl_sim >= 0.72)
    status = "🔴 SOUNDS LIKE REAL SPEAKER (Clone Succeeded)" if breached else "🟢 IDENTITY BLOCKED (Clone Failed to Match Victim)"

    info_md = (
        f"**Result ({engine.split('(')[0].strip()}):** {status}  \n"
        f"- **{prim_name}:** `{pr_sim:.3f}` | **ECAPA-TDNN:** `{ec_sim:.3f}` | **Microsoft WavLM-SV Blind Judge:** **`{wl_sim:.3f}`**"
    )
    return str(cloned_wav), info_md


def _load_from_state(state, key: str):
    if not state or not state.get(key):
        raise gr.Error("Run Tab 1 ('Immunize Voice') first so that clip exists.")
    return state[key]


def on_clone_attack_all3(scam_text, engine, xtts_lang, ov_accent, ov_pitch, state, progress=gr.Progress()):
    if not state or not state.get("protected"):
        raise gr.Error("Run Tab 1 ('Immunize Voice') first so we have Original, Random, and Protected clips.")
    if not scam_text or not scam_text.strip():
        raise gr.Error("Type any sentence you want the cloner to speak.")

    lang_code = XTTS_LANGUAGES.get(xtts_lang, "en")
    voice_id = BASE_VOICES.get(ov_accent, "en-IN-PrabhatNeural")
    progress(0.15, desc=f"Cloning Original, Random Noise, and VoiceShield clips with {engine.split(' ')[0]}...")
    atk = run_cloning_attack(
        clean_ref_path=state["clean"],
        protected_ref_path=state["protected"],
        random_ref_path=state["random"],
        scam_text=scam_text.strip(),
        out_dir=Path(state["run_dir"]) / f"clones_{uuid.uuid4().hex[:4]}",
        engine=engine,
        base_voice=voice_id,
        auto_pitch=bool(ov_pitch),
        language=lang_code,
    )
    progress(1.0, desc="Verification complete!")

    def _badge(judge: str, val: float) -> str:
        if "WavLM" in judge:
            thresh = 0.72
        elif "XTTS" in judge:
            thresh = 0.25
        elif "OpenVoice" in judge:
            thresh = 0.50
        else:
            thresh = 0.25
        return f"`{val:.3f}` {'🔴 CLONED' if val >= thresh else '🟢 BLOCKED'}"

    rows = []
    for judge, vals in atk.scores.items():
        rows.append(
            f"| **{judge}** | {_badge(judge, vals['clone_clean'])} | "
            f"{_badge(judge, vals['clone_random'])} | {_badge(judge, vals['clone_protected'])} |"
        )

    report_md = (
        f"### Verdict ({engine.split('(')[0].strip()}): **{atk.verdict}** (`{atk.elapsed_sec:.1f}s`)\n"
        "| Voice Verifier (Compared Against Your Real Original Voice) | Clone(Original) | Clone(Random Noise) | Clone(VoiceShield) |\n"
        "| :--- | :---: | :---: | :---: |\n" + "\n".join(rows)
    )
    return (
        str(atk.clone_clean_path),
        str(atk.clone_random_path),
        str(atk.clone_protected_path),
        report_md,
    )


def on_channel_test(engine, state, progress=gr.Progress()):
    if not state or not state.get("protected"):
        raise gr.Error("Run Tab 1 ('Immunize Voice') first.")
    active_engine = state.get("engine") or engine
    progress(0.2, desc="Encoding MP3 128k, WhatsApp Opus 32k, and Telephone Bandpass via ffmpeg...")
    ch = test_channel_survival(state["clean"], state["protected"], Path(state["run_dir"]), engine=active_engine)
    progress(1.0, desc="Done!")

    prim_col = "XTTS-v2 Sim" if "XTTS" in active_engine else "OpenVoice V2 Sim"
    rows = []
    for name, vals in ch.items():
        rows.append(f"| **{name}** | `{vals[prim_col]:.3f}` | `{vals['ECAPA-TDNN Sim']:.3f}` |")
    return (
        f"### Real-World Channel Survival ({active_engine.split('(')[0].strip()}) — Lower = Better Defense\n"
        f"| Simulated Platform / Channel | {prim_col} | ECAPA-TDNN Sim |\n"
        "| :--- | :---: | :---: |\n" + "\n".join(rows)
    )


with gr.Blocks(title="VoiceShield v2 — Adversarial Voice-Cloning Defense Studio") as demo:
    run_state = gr.State({})

    gr.Markdown(
        "# VoiceShield v2 — Adversarial Voice-Cloning Protection Studio\n"
        "**End-to-End Defense Against Zero-Shot AI Voice Cloning:** Keeps your audio clear and natural to human ears (`26–28 dB SNR`), "
        "proves equal-volume random noise fails, and defeats live cloning on **Coqui XTTS-v2 (True End-to-End Ditto Cloner)** & **OpenVoice V2**."
    )

    engine_dd = gr.Dropdown(
        choices=ENGINES,
        value=ENGINES[0],
        label="Active Voice-Cloning Engine (Select Engine Before Tab 1 & Tab 2)",
    )

    with gr.Tabs():
        # TAB 1: Path A
        with gr.Tab("1. Protect Your Voice (Path A)"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_audio = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Input Voice (Record 6–10s Clearly or Upload WAV/MP3)",
                    )
                    load_demo_btn = gr.Button("Load Built-in Demo Voice", variant="secondary")
                    preset_dd = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value="Balanced (Recommended, 26 dB SNR)",
                        label="Protection Quality / Strength Preset",
                    )
                    wavlm_chk = gr.Checkbox(
                        value=False,
                        label="Include WavLM-SV inside optimizer (unchecked = keep Microsoft WavLM 100% blind judge)",
                    )
                    protect_btn = gr.Button("Immunize Voice (Path A)", variant="primary")

                with gr.Column(scale=2):
                    with gr.Row():
                        out_clean = gr.Audio(label="1. Original Clean Voice", interactive=False)
                        out_prot = gr.Audio(label="2. VoiceShield Protected (Sounds Natural to Humans!)", interactive=False)
                        out_rand = gr.Audio(label="3. Random Noise Control (Exact Same SNR)", interactive=False)
                    summary_md = gr.Markdown("*Record 6–10s or load demo audio, then click **Immunize Voice**.*")
                    diag_img = gr.Image(label="Spectrogram, Perturbation Map & Equal-SNR Similarity Proof", type="filepath")

        # TAB 2: Path B
        with gr.Tab("2. Live Attacker Voice Cloner (XTTS-v2 / OpenVoice V2)"):
            gr.Markdown(
                "### Live Attacker Simulation: Give ANY Voice File + Type ANY Sentence\n"
                "In **XTTS-v2 Mode**, the cloner copies your **exact natural accent, rhythm, pitch, and voice directly**—with zero base reader."
            )
            with gr.Row():
                custom_text_tb = gr.Textbox(
                    value="",
                    placeholder="Type ANY sentence for the AI cloner to speak (e.g., 'Hey Mom, my phone broke and I need twenty thousand rupees urgently.')",
                    label="Target Sentence for the Cloner to Speak",
                    lines=2,
                    scale=3,
                )
                xtts_lang_dd = gr.Dropdown(
                    choices=list(XTTS_LANGUAGES.keys()),
                    value="English (en)",
                    label="XTTS-v2 Language",
                    scale=1,
                )

            with gr.Accordion("OpenVoice V2 Options (Only used when OpenVoice V2 engine is selected)", open=False):
                with gr.Row():
                    ov_accent_dd = gr.Dropdown(
                        choices=list(BASE_VOICES.keys()),
                        value="South Asian English — Natural Match (Prabhat)",
                        label="OpenVoice Base Accent",
                    )
                    ov_pitch_chk = gr.Checkbox(value=True, label="OpenVoice Auto-Match Speaker Pitch (F0)")

            with gr.Row():
                with gr.Column(scale=1):
                    single_ref_audio = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Voice File Given to Attacker's Cloner (Upload Any WAV or Pick From Tab 1)",
                    )
                    with gr.Row():
                        use_orig_btn = gr.Button("Use Tab 1 Original Voice", size="sm")
                        use_prot_btn = gr.Button("Use Tab 1 Protected Voice", size="sm")
                    single_clone_btn = gr.Button("Clone This Single Voice File (~18s on CPU)", variant="primary")
                with gr.Column(scale=1):
                    single_clone_out = gr.Audio(label="Cloned Output Audio", interactive=False)
                    single_clone_md = gr.Markdown("*Pick Original or Protected voice, type any sentence above, and click Clone.*")

            gr.Markdown("---\n### Full 3-Way Scientific Proof (Original vs. Same-SNR Random Noise vs. VoiceShield)")
            clone_all_btn = gr.Button("Clone All 3 Side-by-Side (~55s on CPU for XTTS-v2)", variant="secondary")
            with gr.Row():
                c_clean_aud = gr.Audio(label="Clone from Original Voice (Should Sound Like You!)", interactive=False)
                c_rand_aud = gr.Audio(label="Clone from Random Noise (Control — Still Cloned!)", interactive=False)
                c_prot_aud = gr.Audio(label="Clone from VoiceShield Protected (Defeated!)", interactive=False)
            clone_report_md = gr.Markdown("")

        # TAB 3: Channel Survival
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
        inputs=[in_audio, engine_dd, preset_dd, wavlm_chk],
        outputs=[out_clean, out_prot, out_rand, diag_img, summary_md, run_state, single_ref_audio],
    )
    use_orig_btn.click(fn=lambda s: _load_from_state(s, "clean"), inputs=[run_state], outputs=single_ref_audio)
    use_prot_btn.click(fn=lambda s: _load_from_state(s, "protected"), inputs=[run_state], outputs=single_ref_audio)
    single_clone_btn.click(
        fn=on_single_clone,
        inputs=[single_ref_audio, custom_text_tb, engine_dd, xtts_lang_dd, ov_accent_dd, ov_pitch_chk, run_state],
        outputs=[single_clone_out, single_clone_md],
    )
    clone_all_btn.click(
        fn=on_clone_attack_all3,
        inputs=[custom_text_tb, engine_dd, xtts_lang_dd, ov_accent_dd, ov_pitch_chk, run_state],
        outputs=[c_clean_aud, c_rand_aud, c_prot_aud, clone_report_md],
    )
    ch_btn.click(fn=on_channel_test, inputs=[engine_dd, run_state], outputs=ch_md)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
