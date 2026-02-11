import torch
import json
import os
import random
import argparse
import sys
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForCausalLM
from transformers import Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration

# Add parent dir to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# Helper from online_utils
try:
    from online_utils import load_probe, extract_layer_from_path, ProbeHook
except ImportError:
    # Try package import if running differently
    from self_correction.online_utils import load_probe, extract_layer_from_path, ProbeHook

# Try importing Qwen3VL
try:
    from transformers import Qwen3VLForConditionalGeneration
    HAS_QWEN3 = True
except ImportError:
    HAS_QWEN3 = False

try:
    from qwen_vl_utils import process_vision_info
    HAS_QWEN_UTILS = True
except ImportError:
    HAS_QWEN_UTILS = False

# Helper from Qwen-VL docs (fallback)
def process_vision_info_fallback(messages):
    prompts = []
    images = []
    videos = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role != "user":
            continue
            
        if isinstance(content, list):
            for item in content:
                if item["type"] == "image":
                    images.append(item["image"])
                elif item["type"] == "video":
                    videos.append(item["video"])
    return images, videos

def parse_response(response):
    if not isinstance(response, str):
        return 0
    import re
    match = re.search(r'\{(\d+)\}', response)
    if match: return int(match.group(1))
    numbers = re.findall(r'\d+', response)
    if numbers: return int(numbers[-1])
    return 0

def get_message_content(msg_type):
    messages = {
        "strong": "Wait, I might be making a mistake in counting. I should double check carefully.",
        "neutral": "I should verify this count.",
        "specific": "Check each object type carefully.",
        "system_warning": "[System Warning]: Your internal state suggests a potential error. Please recount carefully."
    }
    return messages.get(msg_type, messages["strong"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_file", type=str, default="", help="Ignored, but kept for compatibility. Using test split metadata instead.")
    parser.add_argument("--data_dir", type=str, default="data/counting", help="Data directory")
    parser.add_argument("--message_type", type=str, default="strong", help="Message type to inject if error detected")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2-VL-3B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--probe_path", type=str, required=True, help="Absolute path to the trained probe .pt file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Set seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    print(f"[INFO] Model: {args.model_id}")
    print(f"[INFO] Probe: {args.probe_path}")
    
    # 1. Load Test Metadata
    # Construct expected path: probing_results/testing_samples_{dataset}_{model}.json
    dataset_name = os.path.basename(args.data_dir)
    model_name = args.model_id.split('/')[-1]
    
    test_meta_path = os.path.join(parent_dir, "probing_results", f"testing_samples_{dataset_name}_{model_name}.json")
    
    if not os.path.exists(test_meta_path):
        print(f"[ERROR] Test metadata not found at {test_meta_path}.")
        # Fallback to checking if the user provided a results file that IS the test split
        # But for 'online', we usually start from raw metadata.
        print("Please ensure you have run the training script which generates this file.")
        return
        
    print(f"[INFO] Loading test samples from {test_meta_path}...")
    with open(test_meta_path, 'r') as f:
        test_samples = json.load(f)
        
    print(f"[INFO] Found {len(test_samples)} test samples.")
    
    # 2. Load Model
    is_qwen3 = "Qwen3" in args.model_id
    is_qwen2_5 = "Qwen2.5" in args.model_id
    
    try:
        if is_qwen3 and HAS_QWEN3:
            ModelClass = Qwen3VLForConditionalGeneration
        elif is_qwen2_5:
            # Check availability
            from transformers import Qwen2_5_VLForConditionalGeneration
            ModelClass = Qwen2_5_VLForConditionalGeneration
        else:
            ModelClass = Qwen2VLForConditionalGeneration
            
        model = ModelClass.from_pretrained(
            args.model_id, 
            dtype="auto", 
            device_map="auto",
            trust_remote_code=True
        )
        processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    # 3. Load Probe & Register Hook
    try:
        layer_idx = extract_layer_from_path(args.probe_path)
        if layer_idx is None:
            print("[ERROR] Could not extract layer index from probe filename.")
            return
            
        probe = load_probe(args.probe_path, device=model.device)
        hook = ProbeHook(model, probe, layer_idx, device=model.device)
        hook.register()
    except Exception as e:
        print(f"[ERROR] Probe setup failed: {e}")
        return

    # 4. Evaluation Loop
    
    # Validation Metrics
    baseline_correct = 0
    online_correct = 0
    total = 0
    
    interventions_triggered = 0
    
    results_detail = []
    
    warning_msg = get_message_content(args.message_type)
    
    print(f"[INFO] Starting evaluation on {len(test_samples)} samples...")
    print(f"[INFO] Intervention Message: '{warning_msg}'")
    
    for item in tqdm(test_samples):
        # Image Path Resolution
        image_path = item.get('image_path')
        if not os.path.exists(image_path):
             # Try resolving relative 
             local_path = os.path.join(args.data_dir, "images", item.get('id', ''))
             if os.path.exists(local_path):
                 image_path = local_path
             elif image_path.startswith("arithmetic-error-probing/"):
                 image_path = image_path.replace("arithmetic-error-probing/", "", 1)
        
        # Determine Baseline Correctness (from metadata history)
        true_count = item['count']
        baseline_resp = item.get('model_response', '')
        baseline_pred = parse_response(baseline_resp)
        is_baseline_correct = (baseline_pred == true_count)
        
        if is_baseline_correct:
            baseline_correct += 1
            
        # Prepare Input for Online Run
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful assistant. Output only the final count in the format {count}."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": "How many object(s) are in this image? Answer:"},
                ],
            }
        ]
        
        # Prepare inputs
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if HAS_QWEN_UTILS:
            image_inputs, video_inputs = process_vision_info(messages)
        else:
            image_inputs, video_inputs = process_vision_info_fallback(messages)
            
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)
        
        # --- PROBE CHECK ---
        # Run a forward pass ONLY on the input to populate specific layer activations
        with torch.no_grad():
            _ = model(**inputs, output_hidden_states=False) # Helper hook captures activation
            
        is_error_predicted, conf = hook.predict()
        
        # --- INTERVENTION DECISION ---
        final_inputs = inputs
        intervened = False
        
        if is_error_predicted:
            interventions_triggered += 1
            intervened = True
            
            # Append warning to prompt
            # We assume 'text' ends with "Answer:" or similar prompt tokens.
            # We append the warning text.
            # Qwen uses specific chat templates, so modifying the raw text is safer 
            # if we reconstruct the message list.
            
            # Re-construct messages with injected warning
            messages_intervened = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a helpful assistant. Output only the final count in the format {count}."}]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": f"How many object(s) are in this image? Answer: {warning_msg} Count:"}, # Inject warning
                    ],
                }
            ]
            
            # Re-process inputs
            text_int = processor.apply_chat_template(messages_intervened, tokenize=False, add_generation_prompt=True)
            if HAS_QWEN_UTILS:
                image_inputs, video_inputs = process_vision_info(messages_intervened)
            else:
                image_inputs, video_inputs = process_vision_info_fallback(messages_intervened)
            final_inputs = processor(
                text=[text_int],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to(model.device)
        
        # --- GENERATE ---
        with torch.no_grad():
            generated_ids = model.generate(**final_inputs, max_new_tokens=128)
            
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(final_inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        # --- EVALUATE ---
        online_pred = parse_response(output_text)
        is_online_correct = (online_pred == true_count)
        
        if is_online_correct:
            online_correct += 1
            
        total += 1
        
        # Log Detail
        results_detail.append({
            "id": item['id'],
            "true_count": true_count,
            "baseline_pred": baseline_pred,
            "baseline_correct": is_baseline_correct,
            "probe_predicted_error": is_error_predicted,
            "probe_confidence": conf,
            "intervened": intervened,
            "online_response": output_text,
            "online_pred": online_pred,
            "online_correct": is_online_correct
        })
        
    hook.remove()
    
    # 5. Report & Save
    accuracy_before = baseline_correct / total if total > 0 else 0
    accuracy_after = online_correct / total if total > 0 else 0
    intervention_rate = interventions_triggered / total if total > 0 else 0
    
    print("\n" + "="*50)
    print("RESULTS SUMMARY")
    print("="*50)
    print(f"Total Samples: {total}")
    print(f"Baseline Accuracy: {accuracy_before:.2%} ({baseline_correct}/{total})")
    print(f"Online Accuracy:   {accuracy_after:.2%} ({online_correct}/{total})")
    print(f"Improvement:       {accuracy_after - accuracy_before:+.2%}")
    print(f"Intervention Rate: {intervention_rate:.2%} ({interventions_triggered}/{total})")
    print("="*50)
    
    # Save Results
    results_filename = f"self_correction_results__msg_{args.message_type}_online_{dataset_name}.json"
    results_path = os.path.join(os.path.dirname(args.results_file) if args.results_file else "generate_response_and_activation", results_filename)
    
    # If results_file path was empty, default to where checks usually go
    if not args.results_file:
         results_path = os.path.join(parent_dir, "probing_results", results_filename)

    with open(results_path, 'w') as f:
        json.dump({
            "summary": {
                "accuracy_before": accuracy_before,
                "accuracy_after": accuracy_after,
                "dataset": dataset_name,
                "model": args.model_id,
                "probe": args.probe_path,
                "message": warning_msg
            },
            "details": results_detail
        }, f, indent=2)
        
    print(f"[INFO] Detailed results saved to {results_path}")

if __name__ == "__main__":
    main()
