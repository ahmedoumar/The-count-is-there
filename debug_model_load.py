import torch
from transformers import AutoModelForCausalLM, AutoProcessor

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

print(f"Loading model: {MODEL_ID} with AutoModelForCausalLM")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, 
        dtype="auto", 
        device_map="auto",
        trust_remote_code=True
    )
    print("Successfully loaded model with AutoModelForCausalLM")
except Exception as e:
    print(f"Failed to load model with AutoModelForCausalLM: {e}")

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
    print("Qwen2_5_VLForConditionalGeneration is available")
except ImportError:
    print("Qwen2_5_VLForConditionalGeneration is NOT available")
