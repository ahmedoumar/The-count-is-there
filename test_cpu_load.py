import torch
import time
from transformers import AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

def test_cpu_load():
    print(f"\n--- Testing CPU Load (no device_map) ---")
    start = time.time()
    try:
        # device_map=None is default (loads to CPU)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, 
            dtype="auto", 
            trust_remote_code=True
        )
        print(f"Loaded to CPU in {time.time() - start:.2f}s")
        
        start_cuda = time.time()
        model.to("cuda")
        print(f"Moved to CUDA in {time.time() - start_cuda:.2f}s")
        return True
    except Exception as e:
        print(f"Failed: {e}")
        return False

if __name__ == "__main__":
    test_cpu_load()
