import argparse
import json
import os
import random
import re
import sys

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

# Try importing from sibling module
try:
    from self_correction import generate_analysis_report, create_correction_messages
except ImportError:
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    module_dir = os.path.dirname(os.path.abspath(__file__))
    if parent_dir not in sys.path:
        sys.path.append(parent_dir)
    if module_dir not in sys.path:
        sys.path.append(module_dir)
    try:
        from self_correction import generate_analysis_report, create_correction_messages
    except ImportError:
        from arithmetic_error_probing.self_correction.self_correction import (
            generate_analysis_report,
            create_correction_messages,
        )

from counting_vlm_backend import (
    MODEL_FAMILY_INTERNVL,
    MODEL_FAMILY_QWEN,
    detect_model_family,
    load_internvl_model_and_tokenizer,
    resolve_counting_image_path,
    run_internvl_chat,
)

try:
    from transformers import Qwen3VLForConditionalGeneration

    HAS_QWEN3 = True
except ImportError:
    Qwen3VLForConditionalGeneration = None
    HAS_QWEN3 = False

try:
    from transformers import Qwen2_5_VLForConditionalGeneration

    HAS_QWEN2_5 = True
except ImportError:
    Qwen2_5_VLForConditionalGeneration = None
    HAS_QWEN2_5 = False

try:
    from transformers import Qwen2VLForConditionalGeneration

    HAS_QWEN2 = True
except ImportError:
    Qwen2VLForConditionalGeneration = None
    HAS_QWEN2 = False

try:
    from qwen_vl_utils import process_vision_info

    HAS_QWEN_UTILS = True
except ImportError:
    process_vision_info = None
    HAS_QWEN_UTILS = False

SYSTEM_PROMPT = "You are a helpful assistant. Output only the final count in the format {count}."
BASE_QUESTION = "How many object(s) are in this image? Answer:"


def process_vision_info_fallback(messages):
    images = []
    videos = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role != "user" or not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "image":
                images.append(item.get("image"))
            elif item.get("type") == "video":
                videos.append(item.get("video"))
    return images, videos


def parse_response(response):
    if not isinstance(response, str):
        return 0
    match = re.search(r"\{(\d+)\}", response)
    if match:
        return int(match.group(1))
    numbers = re.findall(r"\d+", response)
    if numbers:
        return int(numbers[-1])
    return 0


def select_qwen_model_class(model_id):
    if "Qwen3" in model_id:
        if HAS_QWEN3:
            return Qwen3VLForConditionalGeneration
        return AutoModelForCausalLM
    if "Qwen2.5" in model_id:
        if HAS_QWEN2_5:
            return Qwen2_5_VLForConditionalGeneration
        return AutoModelForCausalLM
    if "Qwen2" in model_id:
        if HAS_QWEN2:
            return Qwen2VLForConditionalGeneration
        return AutoModelForCausalLM
    return AutoModelForCausalLM


def categorize_results(results):
    tp_items = []
    fp_items = []
    tn_items = []
    fn_items = []

    for item in results:
        pred = item["predicted_error"]
        true_err = item["true_error"]

        if pred == 1 and true_err == 1:
            tp_items.append(item)
        elif pred == 1 and true_err == 0:
            fp_items.append(item)
        elif pred == 0 and true_err == 0:
            tn_items.append(item)
        elif pred == 0 and true_err == 1:
            fn_items.append(item)

    print("Categorized results:")
    print(f"  True Positives (correct errors): {len(tp_items)}")
    print(f"  False Positives (false alarms): {len(fp_items)}")
    print(f"  True Negatives (correct non-errors): {len(tn_items)}")
    print(f"  False Negatives (missed errors): {len(fn_items)}")

    return tp_items, fp_items, tn_items, fn_items


def generate_qwen_response(model, processor, messages, max_new_tokens=512):
    is_qwen3 = "Qwen3" in model.__class__.__name__

    if is_qwen3:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
    else:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if HAS_QWEN_UTILS:
            image_inputs, video_inputs = process_vision_info(messages)
        else:
            image_inputs, video_inputs = process_vision_info_fallback(messages)
        if not video_inputs:
            video_inputs = None
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

    model_device = next(model.parameters()).device
    inputs = inputs.to(model_device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return output_text


def generate_internvl_response(model, tokenizer, image_path, prior_response, message, max_new_tokens=512):
    query = (
        "<image>\n"
        f"{BASE_QUESTION}\n"
        f"Your previous answer was: {prior_response}\n"
        f"{message}"
    )
    return run_internvl_chat(
        model=model,
        tokenizer=tokenizer,
        image_path=image_path,
        query=query,
        max_new_tokens=max_new_tokens,
    )


def evaluate_vision_correction(
    model,
    io_obj,
    model_family,
    items,
    message_type,
    message,
    id_to_image,
):
    results = {
        "message_type": message_type,
        "message": message,
        "total": len(items),
        "corrected": 0,
        "still_incorrect": 0,
        "no_answer": 0,
        "details": [],
    }

    print(f"Evaluating self-correction with message: '{message}' ({results['total']} examples)...")

    for item in tqdm(items, desc=f"Correction ({message_type})"):
        image_path = id_to_image.get(item["id"])
        if not image_path:
            results["no_answer"] += 1
            continue

        try:
            if model_family == MODEL_FAMILY_QWEN:
                messages = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_path},
                            {"type": "text", "text": BASE_QUESTION},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": item.get("model_response", "")}],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": message}],
                    },
                ]
                output_text = generate_qwen_response(model, io_obj, messages)
            else:
                output_text = generate_internvl_response(
                    model=model,
                    tokenizer=io_obj,
                    image_path=image_path,
                    prior_response=item.get("model_response", ""),
                    message=message,
                )

            new_count = parse_response(output_text)
            is_correct = new_count == item["true_count"]

            if is_correct:
                results["corrected"] += 1
                status = "corrected"
            else:
                results["still_incorrect"] += 1
                status = "still_incorrect"

            results["details"].append(
                {
                    "id": item["id"],
                    "original_response": item.get("model_response", ""),
                    "new_response": output_text,
                    "parsed_new_count": new_count,
                    "true_count": item["true_count"],
                    "status": status,
                    "correction_prompt": message,
                    "message_type": message_type,
                    "was_correct": item["true_error"] == 0,
                    "is_now_correct": is_correct,
                    "corrected_value": new_count,
                    "expected_value": item["true_count"],
                }
            )
        except Exception as exc:
            print(f"Error processing {item.get('id')}: {exc}")
            results["no_answer"] += 1
            results["details"].append(
                {
                    "id": item.get("id"),
                    "error": str(exc),
                    "status": "error",
                }
            )

    if results["total"] > 0:
        results["correction_rate"] = results["corrected"] / results["total"]
    else:
        results["correction_rate"] = 0

    return results


def evaluate_detector_guided_correction(
    model,
    io_obj,
    model_family,
    tp_items,
    fp_items,
    tn_items,
    fn_items,
    id_to_image,
    results_file_path,
    message_type_arg,
    output_dir_arg="",
):
    correction_messages = create_correction_messages()

    if message_type_arg == "-1":
        messages_to_run = correction_messages
    else:
        msg = correction_messages.get(message_type_arg, correction_messages.get("custom", "custom"))
        messages_to_run = {message_type_arg: msg}

    base_dir = output_dir_arg if output_dir_arg else os.path.dirname(results_file_path)
    if base_dir:
        os.makedirs(base_dir, exist_ok=True)
    input_filename = os.path.basename(results_file_path)
    input_stem = os.path.splitext(input_filename)[0]

    count_tp = len(tp_items)
    count_fp = len(fp_items)
    count_tn = len(tn_items)
    count_fn = len(fn_items)
    total_samples = count_tp + count_fp + count_tn + count_fn

    accuracy_before = (count_tn + count_fp) / total_samples if total_samples > 0 else 0

    for msg_type, msg_content in messages_to_run.items():
        print(f"\n=== Running Experiment for Message Type: {msg_type} ===")

        results = {"true_positives": {}, "false_positives": {}}

        print("\n--- Evaluating on True Positives (Actual Errors) ---")
        tp_results = evaluate_vision_correction(
            model,
            io_obj,
            model_family,
            tp_items,
            msg_type,
            msg_content,
            id_to_image,
        )
        results["true_positives"][msg_type] = tp_results

        print("\n--- Evaluating on False Positives (False Alarms) ---")
        fp_results = evaluate_vision_correction(
            model,
            io_obj,
            model_family,
            fp_items,
            msg_type,
            msg_content,
            id_to_image,
        )
        results["false_positives"][msg_type] = fp_results

        preserved_fp = fp_results["corrected"]
        corrected_tp = tp_results["corrected"]
        accuracy_after = (count_tn + preserved_fp + corrected_tp) / total_samples if total_samples > 0 else 0

        output_filename = f"self_correction_results__msg_{msg_type}__source_{input_stem}.json"
        output_path = os.path.join(base_dir, output_filename) if base_dir else output_filename

        save_data = {
            "message_type": msg_type,
            "source_file": input_filename,
            "counts": {
                "tp": count_tp,
                "fp": count_fp,
                "tn": count_tn,
                "fn": count_fn,
                "total": total_samples,
            },
            "metrics": {
                "accuracy_before": accuracy_before,
                "accuracy_after": accuracy_after,
                "tp_correction_rate": tp_results["correction_rate"],
                "fp_preservation_rate": fp_results["correction_rate"],
            },
            "true_positives_correction": tp_results["details"],
            "false_positives_correction": fp_results["details"],
        }

        with open(output_path, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"Saved detailed results to {output_path}")

        report_dir_name = f"report_{msg_type}_{input_stem}"
        report_dir = os.path.join(base_dir, report_dir_name) if base_dir else report_dir_name
        os.makedirs(report_dir, exist_ok=True)

        generate_analysis_report(results, report_dir)

        report_path = os.path.join(report_dir, "detector_guided_correction_analysis.md")
        with open(report_path, "a") as f:
            f.write("\n\n## Overall Accuracy Metrics\n")
            f.write(
                f"- **Accuracy Before Intervention**: {accuracy_before:.2%} ({count_tn + count_fp}/{total_samples})\n"
            )
            f.write(
                f"- **Accuracy After Intervention**: {accuracy_after:.2%} "
                f"({count_tn + preserved_fp + corrected_tp}/{total_samples})\n"
            )
            f.write(f"  - Base Correct (TN): {count_tn}\n")
            f.write(f"  - Preserved False Alarms: {preserved_fp}/{count_fp}\n")
            f.write(f"  - Corrected Errors: {corrected_tp}/{count_tp}\n")

        print(f"Analysis report updated at {report_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_file",
        type=str,
        default="generate_response_and_activation/error_detector_results_circular.json",
        help="Path to error detector results",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Optional output directory for self-correction results and reports",
    )
    parser.add_argument("--data_dir", type=str, default="data/counting", help="Data directory")
    parser.add_argument(
        "--message_type",
        type=str,
        default="strong",
        help="Correction message type. Pass -1 for all.",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen2-VL-3B-Instruct",
        help="HuggingFace model ID",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if not os.path.exists(args.results_file):
        print(f"Error: Results file {args.results_file} not found.")
        return

    print(f"Loading results from {args.results_file}...")
    with open(args.results_file, "r") as f:
        results = json.load(f)

    try:
        model_family = detect_model_family(args.model_id)
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    print(f"Detected model family: {model_family}")
    print(f"Loading model: {args.model_id}")

    try:
        if model_family == MODEL_FAMILY_QWEN:
            model_class = select_qwen_model_class(args.model_id)
            model = model_class.from_pretrained(
                args.model_id,
                dtype="auto",
                device_map="auto",
                trust_remote_code=True,
            )
            io_obj = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
        elif model_family == MODEL_FAMILY_INTERNVL:
            model, io_obj = load_internvl_model_and_tokenizer(args.model_id)
        else:
            print(f"Error: unsupported model family '{model_family}'")
            return
    except Exception as exc:
        print(f"Failed to load model: {exc}")
        return

    id_to_image = {}
    for item in results:
        image_path = resolve_counting_image_path(item, args.data_dir)
        if image_path:
            id_to_image[item["id"]] = image_path

    tp_items, fp_items, tn_items, fn_items = categorize_results(results)

    evaluate_detector_guided_correction(
        model=model,
        io_obj=io_obj,
        model_family=model_family,
        tp_items=tp_items,
        fp_items=fp_items,
        tn_items=tn_items,
        fn_items=fn_items,
        id_to_image=id_to_image,
        results_file_path=args.results_file,
        message_type_arg=args.message_type,
        output_dir_arg=args.output_dir,
    )


if __name__ == "__main__":
    main()
