# ==============================================================================
# 🎬 AI Video generator using SkyReels-V2
# ==============================================================================
# Author: Rakshit Rao
# Description: A production-ready pipeline to run SkyReels-V2 (1.3B) on free 
#              cloud GPUs (Kaggle/Colab). Features 4-bit quantization and 
#              custom memory management to prevent OOM crashes.
#
# Model:       Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers
# License:     MIT License
# ==============================================================================


import os

# 1. Clean up potential conflicts
print("🧹 Uninstalling conflicting libraries...")
os.system("pip uninstall -y diffusers ftfy")

# 2. Install ftfy EXPLICITLY first (The fix)
print("🔧 Installing ftfy...")
!pip install -q ftfy

# 3. Install the rest of the dependencies
print("⏳ Installing the rest...")
!pip install -q git+https://github.com/huggingface/diffusers.git transformers accelerate sentencepiece spacy bitsandbytes peft

# 4. Verification
try:
    import ftfy
    print("✅ ftfy is successfully installed!")
except ImportError:
    print("❌ ftfy failed to install. Please check your Internet settings.")