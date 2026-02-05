import torch
import time
from transformers import AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

def test_cpu_load():
    print(f"\n--- Testing CPU Load + .to('cuda') ---")
    start = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, 
            dtype="auto", 
            trust_remote_code=True,
            low_cpu_mem_usage=True # Usually good
        )
        print(f"Loaded to CPU in {time.time() - start:.2f}s")
        
        start_cuda = time.time()
        model.to("cuda")
        print(f"Moved to CUDA in {time.time() - start_cuda:.2f}s")
        return True
    except Exception as e:
        print(f"Failed: {e}")
        return False

def test_device_map_cuda():
    print(f"\n--- Testing device_map='cuda' ---")
    start = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, 
            dtype="auto", 
            device_map="cuda",
            trust_remote_code=True
        )
        print(f"Loaded with device_map='cuda' in {time.time() - start:.2f}s")
        return True
    except Exception as e:
        print(f"Failed: {e}")
        return False
        
if __name__ == "__main__":
    # Test device_map="cuda" first as it's the likely winner if accelerate is behaving
    if not test_device_map_cuda():
        print("Skipping CPU test to save time if cuda failed?? No, proceeding.")
        
    test_cpu_load()
