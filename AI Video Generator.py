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

import torch
import gc
from diffusers import (
    AutoModel, 
    SkyReelsV2DiffusionForcingImageToVideoPipeline, 
    UniPCMultistepScheduler
)
from diffusers.utils import export_to_video, load_image
from transformers import UMT5EncoderModel, AutoTokenizer, BitsAndBytesConfig
from PIL import Image

# --- CONFIGURATION ---
# Ensure this path matches your uploaded image
IMAGE_PATH = "/kaggle/input/my-image/input.jpg" 
# Or if you uploaded it directly to output: "your_image.jpg"

# 1. Clear Memory
gc.collect()
torch.cuda.empty_cache()

model_id = "Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers"
print("🚀 Loading Model...")

tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer")

# Load Text Encoder (4-bit Compressed)
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)
text_encoder = UMT5EncoderModel.from_pretrained(
    model_id, 
    subfolder="text_encoder", 
    quantization_config=quant_config, 
    device_map="auto" 
)

# --- THE FIX IS HERE ---
# We load the VAE in float32. 
# This matches the input data type and prevents the "Input float / Bias Half" crash.
print("Loading VAE (float32)...")
vae = AutoModel.from_pretrained(
    model_id, 
    subfolder="vae", 
    torch_dtype=torch.float32  # <--- CHANGED FROM float16 TO float32
).to("cuda")

# 2. Load Pipeline
print("🔧 Assembling I2V Pipeline...")
pipeline = SkyReelsV2DiffusionForcingImageToVideoPipeline.from_pretrained(
    model_id,
    vae=vae,
    text_encoder=text_encoder,
    tokenizer=tokenizer,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map=None
)

# Enable optimizations
pipeline.enable_model_cpu_offload() 
pipeline.enable_attention_slicing()

# 3. Process Image
print(f"🖼️ Loading Image...")
# Drag and drop your image into the output folder if you can't find the path
# input_image = load_image("your_image.jpg").convert("RGB") # Use this if file is next to script
input_image = load_image(IMAGE_PATH).convert("RGB")
input_image = input_image.resize((960, 544), Image.LANCZOS)

# 4. Generate
prompt = "The camera pans slowly to the right, cinematic lighting, 4k, moving elements"
print("Generating Video from Image...")

output = pipeline(
    image=input_image,
    prompt=prompt,
    num_inference_steps=20, 
    height=544,
    width=960,
    num_frames=17,
    base_num_frames=17,
    ar_step=0,
).frames[0]

# Save
output_path = "i2v_fixed_result.mp4"
export_to_video(output, output_path, fps=24)
print(f"🎉 Video Saved: {output_path}")