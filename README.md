### README.md

## 👤 Author
**Rakshit Rao**
* **Role:** Senior SAP Consultant
* **Specialty:** Automation & AI Workflows
* **GitHub:** https://github.com/rakshitrao-dev/

---
**License:** MIT

```markdown
# 🎬 SkyReels-V2: Free Cloud Video Generation Pipeline

**Generate cinematic AI videos for free using SkyReels-V2 on Kaggle & Colab.**

This repository contains optimized Python scripts to run the massive **SkyReels-V2 (1.3B)** model on free-tier cloud GPU environments. It addresses common "Out of Memory" (OOM) crashes by implementing 4-bit quantization, custom pipeline assembly, and precision fixes for the VAE, allowing for seamless generation on hardware with limited RAM.

---

## 🚀 Features
* **Zero Cost:** Runs entirely on free cloud GPUs (Kaggle T4 x2 recommended).
* **Memory Optimized:** Compresses the 22GB Text Encoder to ~6GB using `bitsandbytes` (4-bit quantization), bypassing standard RAM limits.
* **Dual Modes:** Supports both **Text-to-Video (T2V)** and **Image-to-Video (I2V)**.
* **Crash Fixes:** Includes patched VAE loading (float32) to prevent the specific `Input float / Bias Half` precision mismatch error commonly found in Diffusers.

---

## 🛠️ Prerequisites
* **Kaggle Account** (Verified phone number required to unlock the "T4 x2" accelerator).
* **Google Colab Account** (Optional fallback, though Kaggle is recommended for its 30GB System RAM).

---

## 📦 Installation & Usage (Kaggle Recommended)

### 1. Setup Environment
1.  Create a new Notebook on [Kaggle](https://www.kaggle.com/).
2.  **Crucial Settings:** In the right sidebar:
    * Set **Accelerator** to `GPU T4 x2` (Unlocks 30GB RAM).
    * Set **Internet** to `On`.

### 2. Install Dependencies
Run the included `installer.py` script logic in your first cell. This handles the complex dependency chain and ensures `ftfy` installs correctly.

```python
import os

# Clean up conflicts
print("🧹 Cleaning old libraries...")
os.system("pip uninstall -y diffusers ftfy")

print("🔧 Installing dependencies...")
!pip install -q ftfy
!pip install -q git+[https://github.com/huggingface/diffusers.git](https://github.com/huggingface/diffusers.git) transformers accelerate sentencepiece spacy bitsandbytes peft

print("✅ Installation Complete. PLEASE RESTART KERNEL NOW.")

```

**⚠️ IMPORTANT:** After running this, click **"Restart Session"** (circular arrow icon) in the Kaggle toolbar. Do NOT run the installation cell again after restarting.

### 3. Generate Video

Run the main script (`AI Video Generator.py`).

* **Image-to-Video:** Upload an image to Kaggle and set the `IMAGE_PATH`.
* **Text-to-Video:** Simply remove the `image=` argument from the pipeline call.

```python
# Example Configuration
IMAGE_PATH = "/kaggle/input/my-dataset/input.jpg"
prompt = "The camera pans slowly to the right, cinematic lighting, 4k"

```

---

## 📄 Key Technical Fixes Implemented

### 1. The "12GB RAM Limit" Fix

Standard loading crashes free tier GPUs because the UMT5 Text Encoder (22GB) overflows System RAM.

* **Solution:** We utilize `BitsAndBytesConfig` to load the encoder directly into GPU VRAM with **4-bit quantization**, skipping the CPU RAM bottleneck entirely.

### 2. The "Bias/Half" Crash

The VAE decoder often fails with `RuntimeError: Input type (float) and bias type (c10::Half)`.

* **Solution:** The script forces the VAE component to load in `torch.float32` while keeping the transformer in `float16`.
```python
vae = AutoModel.from_pretrained(..., torch_dtype=torch.float32)

```


*Note: For longer videos (e.g., 5 minutes), it is recommended to generate multiple short clips and stitch them externally.*

---

## 📜 Credits

* **Model:** [Skywork/SkyReels-V2](https://huggingface.co/Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers)
* **Library:** [Hugging Face Diffusers](https://github.com/huggingface/diffusers)

---
