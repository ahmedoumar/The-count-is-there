import json
import os
import re

def parse_response(response):
    # Handle non-string inputs
    if not isinstance(response, str):
        return 0 # Fallback
        
    match = re.search(r'\{(\d+)\}', response)
    if match: return int(match.group(1))
    
    numbers = re.findall(r'\d+', response)
    if numbers: return int(numbers[-1])
    
    return 0 

def check_metadata(metadata_path):
    print(f"Checking metadata at {metadata_path}")
    if not os.path.exists(metadata_path):
        print(f"File not found: {metadata_path}")
        return

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    out_of_bounds_count = 0
    total_count = 0
    
    for item in metadata:
        model_pred = parse_response(item.get('model_response', ''))
        total_count += 1
        
        if model_pred < 0 or model_pred > 9:
            print(f"Found out of bounds value: {model_pred} (original response: {item.get('model_response', '')})")
            out_of_bounds_count += 1
            if out_of_bounds_count >= 10:
                print("Found at least 10 out of bounds values, stopping output...")
                break
    
    if out_of_bounds_count == 0:
        print("No out of bounds values found.")
    else:
        print(f"Found {out_of_bounds_count} out of bounds values out of {total_count} checked.")

if __name__ == "__main__":
    # Path derived from looking at directory structure
    metadata_path = "/workspace/Ahmed/arithmetic-error-probing/arithmetic-error-probing/generate_response_and_activation/Qwen3-VL-2B-Instruct_sing_col_sing_shape_responses.json"
    check_metadata(metadata_path)
