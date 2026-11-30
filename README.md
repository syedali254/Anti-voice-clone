# VoiceShield (`version-1`) — Adversarial Voice-Cloning Protection & Red-Team Verification Studio

**VoiceShield** is a defensive AI security toolkit that protects human speech recordings (WhatsApp voice notes, social media clips, podcasts, executive announcements) against unauthorized **zero-shot AI voice cloning**.

Instead of adding simple static noise—which degrades audio without fooling neural speaker encoders—VoiceShield computes **speech-envelope-gated adversarial perturbations** within a strict Signal-to-Noise Ratio (SNR) budget (`20–27 dB`), shifting the extracted AI voiceprint toward an opposite decoy speaker while keeping speech clear and intelligible to human listeners.

---

## Key Capabilities (`version-1` POC)

1. **Path A — Voice Immunization + Equal-SNR Random Noise Proof (`voiceshield/shield.py`)**
   - Optimizes waveform perturbations jointly against **OpenVoice V2** (`ReferenceEncoder` with multi-window voiced-segment pooling) and **SpeechBrain ECAPA-TDNN** biometric speaker verification.
   - **Speech-Envelope Gating & Smoothness Regularization:** Suppresses noise during silent pauses and concentrates energy inside active spoken words (`STOI ~0.96+` clarity).
   - **16-bit PCM Straight-Through Quantization + EoT:** Trains across 16-bit WAV quantization and random micro-shifts so perturbations survive saving to disk and re-encoding.
   - **Scientific Control Baseline:** Automatically generates a **Random Noise clip at the exact same SNR (dB)** to prove side-by-side that random noise fails to stop voice cloning while targeted adversarial optimization breaks speaker matching.

2. **Path B — Live Red-Team Voice Cloning & Blind Biometric Referee (`voiceshield/cloner.py`)**
   - Simulates an attacker attempting zero-shot voice synthesis with **OpenVoice V2 (`ToneColorConverter`)** using any custom text sentence, regional cadence (`South Asian`, `Pakistani`, `US`, `UK`, `Urdu`), and automatic fundamental pitch (`F0`) alignment.
   - Grades clones from **Original**, **Equal-SNR Random Noise**, and **VoiceShield Protected** audio across three verifiers—including **`microsoft/wavlm-base-plus-sv`**, held out as a **100% blind 3rd-party Transformer judge**.

3. **Real-World Channel & Compression Survival**
   - Stress-tests protected audio through `ffmpeg` across **MP3 128 kbps** (Instagram/YouTube), **Opus 32 kbps** (WhatsApp voice notes), and **300–3400 Hz Telephone Bandpass** filtering.

4. **Interactive Gradio Security Studio (`app.py`)**
   - 3-tab browser dashboard for live microphone recording/upload, spectrogram + perturbation visualization, standalone or 3-way cloning tests, and compression survival benchmarks.

---

## Known Constraints & Limitations in `version-1`

To run end-to-end in seconds on a standard **CPU-only Windows laptop** (~230 MB core weights, no NVIDIA GPU required), `version-1` has the following intentional engineering trade-offs:

1. **Lightweight Cloner Fidelity Constraint (`OpenVoice V2` Tone Conversion vs. Full Prosody Cloning):**
   - `OpenVoice V2` (`131 MB`) is a **decoupled tone-color converter**: it transfers vocal-cord timbre onto a base TTS utterance (`edge-tts` + `F0` pitch alignment) rather than generating end-to-end personal prosody, micro-pronunciation, and rhythm directly from raw audio.
   - As a result, even when cloning an *unprotected* original clip, `OpenVoice V2` captures recognizable vocal timbre and biometric similarity (`WavLM-SV ~0.88`), while personal speaking rhythm and accent nuances remain bounded by the base TTS voice rather than sounding 100% "ditto" like heavier autoregressive/diffusion models (e.g., `XTTS-v2` or `F5-TTS`, planned for `version-2`).
2. **Model-Transfer Scope:**
   - Perturbations are strongest against embedding-conditioned zero-shot cloners and speaker verifiers (`OpenVoice V2`, `ECAPA-TDNN`, and downstream `WavLM-SV` verification of cloned speech). Unseen generative architectures using raw acoustic prompt tokens without speaker-embedding bottlenecks may require adding their conditioning encoders to the surrogate ensemble.
3. **Audibility vs. Strength Trade-Off:**
   - Stronger presets (`20 dB SNR`) survive aggressive compression (`Opus 32k` / phone bandpass) better, while subtle presets (`27 dB SNR`) minimize faint background texture on quiet studio headphones.

---

## Quick Start (Windows + `uv` or `pip`, CPU-Friendly)

Prerequisites: `ffmpeg` on `PATH` and Python `3.10`.

```powershell
# 1. Create virtual environment
uv venv --python 3.10 .venv

# 2. Install dependencies
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe --no-deps git+https://github.com/myshell-ai/OpenVoice.git

# 3. Launch Web Studio (http://127.0.0.1:7860)
.\run_app.bat
```

*(Model checkpoints for `OpenVoice V2`, `SpeechBrain ECAPA-TDNN`, and `Microsoft WavLM-SV` download automatically on first run into `checkpoints/`.)*

---

## Project Structure

```text
├── app.py                  # 3-Tab Gradio Web Studio UI
├── run_app.bat             # One-click Windows launcher
├── test_pipeline.py        # End-to-end CLI verification & benchmark script
├── requirements.txt        # Python dependencies
└── voiceshield/
    ├── models.py           # Differentiable OpenVoice V2, ECAPA-TDNN, Blind WavLM-SV & TTS helpers
    ├── shield.py           # Envelope-gated SNR-ball ensemble optimizer & diagnostic plots
    └── cloner.py           # Zero-shot cloning attack simulator & ffmpeg channel survival tests
```
