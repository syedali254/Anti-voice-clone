# VoiceShield (`version-2`) — High-Fidelity Adversarial Voice-Cloning Protection Studio

**VoiceShield v2** is a complete end-to-end defensive AI security application that immunizes personal voice recordings against **high-fidelity zero-shot AI voice cloning (`Coqui XTTS-v2` and `OpenVoice V2`)** while keeping the protected audio clear and virtually indistinguishable to human ears (`26–28 dB SNR`, `STOI ~0.96+`).

---

## What's New in `version-2` (Solving the `version-1` Cloner Fidelity Constraint)

| Feature | `version-1` (`OpenVoice V2` Only) | **`version-2` (Dual-Engine: `XTTS-v2` + `OpenVoice V2`)** |
| :--- | :--- | :--- |
| **Unprotected Clone Quality** | Paints vocal tone over an intermediate TTS reader (cadence/accent differs from speaker). | **True end-to-end "ditto" zero-shot cloning via `Coqui XTTS-v2`** — copies real accent, speaking rhythm, pitch, and vocal identity directly from 6–10s audio. |
| **Human Imperceptibility** | Envelope-gated `24 dB` perturbation. | **Velvety 3-tap low-pass + speech-envelope gating at `26–28 dB SNR`** — smooth, clean, no static in silent pauses. |
| **Adversarial Surrogate** | `OpenVoice ReferenceEncoder` + `ECAPA-TDNN`. | Directly targets **`XTTS-v2` HiFiGAN `ResNet` speaker encoder + `ECAPA-TDNN`** (with `OpenVoice V2` preserved as a selectable fast engine). |
| **Verified Blind Judge Proof** | Tested on tone-converted audio. | On live microphone speech at `26 dB SNR`: **`Clone(Original) = 0.939`**, **`Clone(Random Noise) = 0.911`** *(fails!)*, **`Clone(VoiceShield) = 0.499–0.576`** *(blocked across all 3 verifiers!)*. |

---

## Verified Benchmark on Live Microphone Voice (`26.00 dB SNR`, `STOI = 0.965`)

| Biometric Verifier (vs. Victim's Real Voice) | `Clone(Original)` | `Clone(Random Noise — Same 26 dB)` | **`Clone(VoiceShield — Same 26 dB)`** |
| :--- | :---: | :---: | :---: |
| **XTTS-v2 Speaker ResNet** | `0.514` 🔴 CLONED | `0.467` 🔴 CLONED | **`-0.088` 🟢 BLOCKED** |
| **SpeechBrain ECAPA-TDNN** | `0.428` 🔴 CLONED | `0.450` 🔴 CLONED | **`-0.204` 🟢 BLOCKED** |
| **Microsoft `WavLM-SV` *(100% Blind Judge)*** | **`0.939` 🔴 CLONED** | **`0.911` 🔴 CLONED** | **`0.576` 🟢 BLOCKED** |

---

## Quick Start (Windows CPU, Python 3.10 + `uv`)

```powershell
# 1. Create virtual environment
uv venv --python 3.10 .venv

# 2. Install dependencies
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe --no-deps git+https://github.com/myshell-ai/OpenVoice.git

# 3. Launch Web Studio (http://127.0.0.1:7860)
.\run_app.bat
```

*(Pretrained weights for `coqui/XTTS-v2`, `SpeechBrain ECAPA-TDNN`, `Microsoft WavLM-SV`, and `OpenVoice V2` download automatically on first run into `checkpoints/`.)*

---

## Project Structure

```text
├── app.py                     # 3-Tab Gradio Web Studio (XTTS-v2 Ditto + OpenVoice V2)
├── run_app.bat                # One-click Windows launcher
├── test_pipeline.py           # End-to-end CLI verification script
├── requirements.txt           # Pinned Python dependencies
└── voiceshield/
    ├── xtts_engine.py         # Differentiable Coqui XTTS-v2 loader + zero-shot cloner (soundfile IO)
    ├── models.py              # OpenVoice V2, SpeechBrain ECAPA-TDNN, Blind WavLM-SV & decoy anchors
    ├── shield.py              # Velvety low-pass + speech-envelope SNR-ball ensemble optimizer
    └── cloner.py              # Dual-engine cloning attack harness & ffmpeg channel survival tests
```
