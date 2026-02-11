import torch
import json
import os
import random
import argparse
import numpy as np
from transformers import AutoProcessor, AutoModelForCausalLM
from tqdm import tqdm
import re
import sys
from pathlib import Path

# Try importing from sibling module
# Try importing from sibling module
try:
    # When running as script from inside the dir, or if dir is in path
    from self_correction import generate_analysis_report, create_correction_messages
except ImportError:
    # Fallback: add parent directory to path to allow importing sibling module
    import sys
    # Add the parent directory (arithmetic-error-probing) to sys.path
    self_correction_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if self_correction_parent_dir not in sys.path:
        sys.path.append(self_correction_parent_dir)
    
    # Also add the directory containing self_correction.py
    self_correction_module_dir = os.path.dirname(os.path.abspath(__file__))
    if self_correction_module_dir not in sys.path:
        sys.path.append(self_correction_module_dir)
        
    try:
        from self_correction import generate_analysis_report, create_correction_messages
    except ImportError:
         print(f"[DEBUG] Falling back to importing with full path")
         from arithmetic_error_probing.self_correction.self_correction import generate_analysis_report, create_correction_messages

# Try importing Qwen3VL, Qwen2.5VL, Qwen2VL, and AutoModel
try:
    from transformers import Qwen3VLForConditionalGeneration
    HAS_QWEN3 = True
except ImportError:
    HAS_QWEN3 = False

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
    HAS_QWEN2_5 = True
except ImportError:
    HAS_QWEN2_5 = False

try:
    from transformers import Qwen2VLForConditionalGeneration
    HAS_QWEN2 = True
except ImportError:
    HAS_QWEN2 = False

try:
    from qwen_vl_utils import process_vision_info
    HAS_QWEN_UTILS = True
    print("[DEBUG] qwen_vl_utils imported successfully")
except ImportError as e:
    HAS_QWEN_UTILS = False
    print(f"[DEBUG] qwen_vl_utils import failed: {e}")

# Helper from Qwen-VL docs (fallback if qwen_vl_utils is missing or for specific needs)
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
    # Handle non-string inputs
    if not isinstance(response, str):
        return 0
    match = re.search(r'\{(\d+)\}', response)
    if match: return int(match.group(1))
    numbers = re.findall(r'\d+', response)
    if numbers: return int(numbers[-1])
    return 0



def categorize_results(results):
    """
    Categorize detector results into TP, FP, TN, FN based on predicted_error and true_error.
    """
    tp_items = [] # Predicted Error (1) and True Error (1)
    fp_items = [] # Predicted Error (1) and True Correct (0)
    tn_items = [] # Predicted Correct (0) and True Correct (0)
    fn_items = [] # Predicted Correct (0) and True Error (1)
    
    for item in results:
        pred = item['predicted_error']
        true_err = item['true_error']
        
        if pred == 1 and true_err == 1:
            tp_items.append(item)
        elif pred == 1 and true_err == 0:
            fp_items.append(item)
        elif pred == 0 and true_err == 0:
            tn_items.append(item)
        elif pred == 0 and true_err == 1:
            fn_items.append(item)
            
    print(f"Categorized results:")
    print(f"  True Positives (correct errors): {len(tp_items)}")
    print(f"  False Positives (false alarms): {len(fp_items)}")
    print(f"  True Negatives (correct non-errors): {len(tn_items)}")
    print(f"  False Negatives (missed errors): {len(fn_items)}")
    
    return tp_items, fp_items, tn_items, fn_items

def evaluate_vision_correction(model, processor, items, message_type, message, id_to_image):
    """
    Evaluate self-correction on a list of items using Qwen-VL.
    """
    results = {
        "message_type": message_type,
        "message": message,
        "total": len(items),
        "corrected": 0,
        "still_incorrect": 0,
        "no_answer": 0,
        "details": []
    }
    
    print(f"Evaluating self-correction with message: '{message}' ({results['total']} examples)...")
    
    # Determine model type from model class name or config if possible, 
    # but since we don't pass that easily, we can infer from the processor or just check the model object type name
    model_class_name = model.__class__.__name__
    is_qwen3 = "Qwen3" in model_class_name
    
    for i, item in enumerate(tqdm(items, desc=f"Correction ({message_type})")):
        image_path = id_to_image.get(item['id'])
        if not image_path:
            results["no_answer"] += 1
            continue
            
        # Construct correction prompt
        # Construct correction prompt
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful assistant. Output only the final count in the format {count}."}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": f"How many object(s) are in this image? Answer:"},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": item['model_response']}]
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": message}]
            }
        ]
        
        try:
            # Prepare input
            inputs = None
            if is_qwen3:
                 inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
                )
            else:
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                
                if HAS_QWEN_UTILS:
                    image_inputs, video_inputs = process_vision_info(messages)
                else:
                    image_inputs, video_inputs = process_vision_info_fallback(messages)
                
                if not video_inputs: video_inputs = None
                
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )

            inputs = inputs.to(model.device)
            
            # Generate correction
            generated_ids = model.generate(**inputs, max_new_tokens=512)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            
            new_count = parse_response(output_text)
            
            # Evaluate
            # For TP items (Actual Errors), we want new_count == true_count
            # For FP items (False Alarms), we want new_count == true_count (Preservation)
            
            is_correct = (new_count == item['true_count'])
            
            status = "unknown"
            if is_correct:
                results["corrected"] += 1 # Or "preserved" for FP, logic is same (matches ground truth)
                status = "corrected"
            else:
                results["still_incorrect"] += 1
                status = "still_incorrect"
                
            results["details"].append({
                "id": item['id'],
                "original_response": item['model_response'],
                "new_response": output_text,
                "parsed_new_count": new_count,
                "true_count": item['true_count'],
                "status": status,
                "correction_prompt": message,
                "message_type": message_type,
                "was_correct": (item['true_error'] == 0),
                "is_now_correct": is_correct,
                "corrected_value": new_count,
                "expected_value": item['true_count']
            })
            
        except Exception as e:
            print(f"Error processing {item['id']}: {e}")
            results["no_answer"] += 1
            results["details"].append({
                "id": item['id'],
                "error": str(e),
                "status": "error"
            })

    # Calculate rate
    if results["total"] > 0:
        results["correction_rate"] = results["corrected"] / results["total"]
    else:
        results["correction_rate"] = 0
        
    return results

def evaluate_detector_guided_correction(model, processor, tp_items, fp_items, tn_items, fn_items, id_to_image, results_file_path, message_type_arg):
    """
    Orchestrator for detector-guided correction.
    """
    # Get correction messages
    correction_messages = create_correction_messages()
    
    # Determine which messages to run
    if message_type_arg == "-1":
        messages_to_run = correction_messages
    else:
        msg = correction_messages.get(message_type_arg, correction_messages.get("custom", "custom"))
        messages_to_run = {message_type_arg: msg}
        
    # Base directory for results
    base_dir = os.path.dirname(results_file_path)
    input_filename = os.path.basename(results_file_path)
    input_stem = os.path.splitext(input_filename)[0]
    
    # Calculate counts for overall accuracy
    count_tp = len(tp_items)
    count_fp = len(fp_items)
    count_tn = len(tn_items)
    count_fn = len(fn_items)
    total_samples = count_tp + count_fp + count_tn + count_fn
    
    # Accuracy Before: (TN + FP) / Total. 
    # Note: FP means Detector said Error (1) but True Error is 0 (Correct). So FP items are actually CORRECT answers.
    # TN means Detector said Correct (0) and True Error is 0 (Correct). So TN items are actually CORRECT answers.
    # So Correct Before = TN + FP.
    accuracy_before = (count_tn + count_fp) / total_samples if total_samples > 0 else 0
    
    for msg_type, msg_content in messages_to_run.items():
        print(f"\n=== Running Experiment for Message Type: {msg_type} ===")
        
        # Results container matching generate_analysis_report structure
        results = {
            "true_positives": {},
            "false_positives": {}
        }
        
        # Run on True Positives (Actual Errors)
        print("\n--- Evaluating on True Positives (Actual Errors) ---")
        tp_results = evaluate_vision_correction(model, processor, tp_items, msg_type, msg_content, id_to_image)
        results["true_positives"][msg_type] = tp_results
        
        # Run on False Positives (False Alarms - Actually Correct)
        print("\n--- Evaluating on False Positives (False Alarms) ---")
        fp_results = evaluate_vision_correction(model, processor, fp_items, msg_type, msg_content, id_to_image)
        results["false_positives"][msg_type] = fp_results
        
        # Calculate Accuracy After
        # Accuracy After = (TN + Preserved_FP + Corrected_TP) / Total
        # TN items are untouched, so they remain correct.
        # FP items: 'corrected' count in fp_results means they matched ground truth (preserved).
        # TP items: 'corrected' count in tp_results means they matched ground truth (fixed).
        # FN items: untouched, remain errors.
        
        preserved_fp = fp_results["corrected"]
        corrected_tp = tp_results["corrected"]
        
        accuracy_after = (count_tn + preserved_fp + corrected_tp) / total_samples if total_samples > 0 else 0
        
        # Save detailed results
        output_filename = f"self_correction_results__msg_{msg_type}__source_{input_stem}.json"
        output_path = os.path.join(base_dir, output_filename)
        
        # We save a structure that includes the detailed lists and the summary counts
        save_data = {
            "message_type": msg_type,
            "source_file": input_filename,
            "counts": {
                "tp": count_tp,
                "fp": count_fp,
                "tn": count_tn,
                "fn": count_fn,
                "total": total_samples
            },
            "metrics": {
                "accuracy_before": accuracy_before,
                "accuracy_after": accuracy_after,
                "tp_correction_rate": tp_results["correction_rate"],
                "fp_preservation_rate": fp_results["correction_rate"]
            },
            "true_positives_correction": tp_results["details"],
            "false_positives_correction": fp_results["details"]
        }
        
        with open(output_path, 'w') as f:
            json.dump(save_data, f, indent=2)
        print(f"Saved detailed results to {output_path}")
        
        # Generate Analysis Report
        # We need to adapt the 'results' dict to what generate_analysis_report expects if we want to use it directly.
        # generate_analysis_report takes a dict with "true_positives" and "false_positives" keys, 
        # where values are dicts keyed by message_type.
        # We are running one message type at a time here (or iterating).
        # To use the report generator effectively for a single message type, we pass the single-entry dicts.
        
        report_dir = os.path.join(base_dir, f"report_{msg_type}_{input_stem}")
        os.makedirs(report_dir, exist_ok=True)
        
        generate_analysis_report(results, report_dir)
        
        # Append Overall Accuracy to the report
        report_path = os.path.join(report_dir, "detector_guided_correction_analysis.md")
        with open(report_path, 'a') as f:
            f.write("\n\n## Overall Accuracy Metrics\n")
            f.write(f"- **Accuracy Before Intervention**: {accuracy_before:.2%} ({count_tn + count_fp}/{total_samples})\n")
            f.write(f"- **Accuracy After Intervention**: {accuracy_after:.2%} ({count_tn + preserved_fp + corrected_tp}/{total_samples})\n")
            f.write(f"  - Base Correct (TN): {count_tn}\n")
            f.write(f"  - Preserved False Alarms: {preserved_fp}/{count_fp}\n")
            f.write(f"  - Corrected Errors: {corrected_tp}/{count_tp}\n")
            
        print(f"Analysis report updated at {report_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_file", type=str, default="generate_response_and_activation/error_detector_results_circular.json", help="Path to error detector results")
    parser.add_argument("--data_dir", type=str, default="data/counting", help="Data directory")
    parser.add_argument("--message_type", type=str, default="strong", help="Correction message type: suspecious, neutral, specific, stronger, detailed, custom. Pass -1 for all.")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2-VL-3B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Set seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    MODEL_ID = args.model_id

    if not os.path.exists(args.results_file):
        print(f"Error: Results file {args.results_file} not found.")
        return

    print(f"Loading results from {args.results_file}...")
    with open(args.results_file, 'r') as f:
        results = json.load(f)

    # Determine Model Class and Type
    is_qwen3 = "Qwen3" in MODEL_ID
    is_qwen2_5 = "Qwen2.5" in MODEL_ID
    is_qwen2 = "Qwen2" in MODEL_ID and not is_qwen2_5
    
    ModelClass = AutoModelForCausalLM # Default fallback
    
    if is_qwen3:
        if HAS_QWEN3:
            ModelClass = Qwen3VLForConditionalGeneration
            print(f"Detected Qwen3 model, using Qwen3VLForConditionalGeneration")
        else:
            print(f"Detected Qwen3 model but Qwen3VLForConditionalGeneration not found, using AutoModelForCausalLM")
    elif is_qwen2_5:
        if HAS_QWEN2_5:
            ModelClass = Qwen2_5_VLForConditionalGeneration
            print(f"Detected Qwen2.5 model, using Qwen2_5_VLForConditionalGeneration")
        else:
             print(f"Detected Qwen2.5 model but Qwen2_5_VLForConditionalGeneration not found, using AutoModelForCausalLM")
    elif is_qwen2:
        if HAS_QWEN2:
            ModelClass = Qwen2VLForConditionalGeneration
            print(f"Detected Qwen2 model, using Qwen2VLForConditionalGeneration")
        else:
             print(f"Detected Qwen2 model but Qwen2VLForConditionalGeneration not found, using AutoModelForCausalLM")
    else:
        print(f"Model type not explicitly detected from ID, using AutoModelForCausalLM")

    # Load Model
    print(f"Loading model: {MODEL_ID}")
    try:
        model = ModelClass.from_pretrained(
            MODEL_ID, 
            dtype="auto", 
            device_map="auto",
            trust_remote_code=True
        )
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # Load image paths relative to data_dir
    # item['id'] is the filename, e.g. 000600.png
    # structure is data_dir/images/filename
    id_to_image = {}
    
    # We iterate over the results to build the map, or we can just build it on demand.
    # But evaluating functions expect a map.
    # Let's populate it for all items in results.
    all_items = []
    # Results is either a list (if categorized?) or we need to extract IDs.
    # Actually categorize_results takes 'results' which is a list.
    for item in results:
        image_filename = item['id']
        # Construct absolute path: args.data_dir/images/filename
        # args.data_dir is e.g. "data/counting" or "data/sing_col_sing_shape"
        img_path = os.path.abspath(os.path.join(args.data_dir, "images", image_filename))
        id_to_image[item['id']] = img_path

    # Categorize results
    tp_items, fp_items, tn_items, fn_items = categorize_results(results)
    
    # Run Evaluation
    evaluate_detector_guided_correction(
        model, processor, 
        tp_items, fp_items, tn_items, fn_items, 
        id_to_image, 
        args.results_file, 
        args.message_type
    )

if __name__ == "__main__":
    main()
