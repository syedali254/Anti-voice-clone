# 🛡️ VoiceShield (`version-3`) — Proactive Adversarial Defense Against Flagship AI Voice Cloning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syedali254/Anti-voice-clone/blob/version-3/VoiceShield_Colab_GPU.ipynb)

**VoiceShield v3** protects personal voice recordings against state-of-the-art **zero-shot AI voice cloners (`Resemble AI Chatterbox` and `SWivid F5-TTS`)**. Using GPU-accelerated multi-pathway adversarial optimization, it keeps your speech clear and recognizable to human listeners (`~93–96%` speech clarity, silent pauses gated) while causing unauthorized AI cloners to synthesize a noticeably different speaker identity.

---

## 🚀 Fastest Demo Setup: 1-Click Google Colab T4 GPU (Recommended)

1. Click the **[Open In Colab](https://colab.research.google.com/github/syedali254/Anti-voice-clone/blob/version-3/VoiceShield_Colab_GPU.ipynb)** badge above (ensure **Runtime → Change runtime type → T4 GPU** is selected).
2. Run **Cell 1** (~2 minutes — zero runtime restarts required).
3. Run **Cell 2** and click the generated **`https://xxxx.gradio.live`** link to open the full VoiceShield Studio in your browser:
   - **Protect Audio (Tab 1):** ~5–8 seconds on T4 GPU.
   - **High-Fidelity Ditto Clone (Tab 2):** ~2–4 seconds per clip on T4 GPU.

*(Note: For offline CPU-only Windows laptops without an NVIDIA GPU, switch to the [`version-2`](https://github.com/syedali254/Anti-voice-clone/tree/version-2) branch.)*

---

## 🔬 How `version-3` Defeats Both `Chatterbox` and `F5-TTS`

| Flagship Cloner | Internal Pathways Targeted Simultaneously | Expected Outcome |
| :--- | :--- | :--- |
| **Resemble AI `Chatterbox`** *(0.5B Llama + `S3Gen`)* | 1) `VoiceEncoder` (256-d LSTM style vector)<br>2) `CAMPPlus` (192-d speaker x-vector)<br>3) `S3Gen` 24 kHz Mel `prompt_feat` profile<br>4) `Whisper` / `S3Tokenizer` + `WavLM` + `ECAPA` | **Unprotected:** Studio-grade *ditto* clone of your voice.<br>**Protected:** Synthesizes a clearly different speaker while Equal-SNR Random Noise still gets cloned. |
| **`F5-TTS`** *(Diffusion Transformer Flow-Matching)* | 1) Direct single-step `CFM / DiT` velocity-field pull toward opposite decoy voice<br>2) `Whisper` auto-transcription alignment disruption<br>3) 100-bin `MelSpec` formant profile + `WavLM` + `ECAPA` | **Unprotected:** Accurate accent + rhythm + timbre *ditto* clone.<br>**Protected:** Loses prompt alignment & vocal timbre, producing a distinct non-matching speaker. |

---

## Scope & Research Boundaries

- Evaluated end-to-end against leading open-source neural voice synthesis families (`OpenVoice V2` in `v1`, `Coqui XTTS-v2` in `v2`, and `Resemble AI Chatterbox` + `F5-TTS` in `v3`) alongside independent speaker verification (`SpeechBrain ECAPA-TDNN` & `Microsoft WavLM-SV`) and lossy platform codecs (`WhatsApp Opus 32k`, `Social Media MP3 128k`, `Telephone Bandpass`).
- Closed-source commercial platforms (e.g., paid proprietary APIs with undisclosed server-side denoising) remain outside local white-box surrogate access and represent ongoing black-box transfer research.
