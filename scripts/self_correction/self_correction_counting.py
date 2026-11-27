import argparse
import json
import os
import random
import re
import sys

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(MODULE_DIR)
if MODULE_DIR not in sys.path:
    sys.path.append(MODULE_DIR)
if PARENT_DIR not in sys.path:
    sys.path.append(PARENT_DIR)

from entropy_baseline_counting import (
    build_candidate_token_map,
    compute_binary_metrics,
    normalize_text,
    score_sample,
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

WORD_TO_INT = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
}


def load_self_correction_helpers():
    try:
        from self_correction import generate_analysis_report, create_correction_messages

        return generate_analysis_report, create_correction_messages
    except ImportError:
        from arithmetic_error_probing.self_correction.self_correction import (
            generate_analysis_report,
            create_correction_messages,
        )

        return generate_analysis_report, create_correction_messages


def get_correction_messages():
    _, create_correction_messages = load_self_correction_helpers()
    return create_correction_messages()


def run_analysis_report(results, report_dir):
    generate_analysis_report, _ = load_self_correction_helpers()
    generate_analysis_report(results, report_dir)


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
    # Step 1: preferred format {N}
    match = re.search(r"\{(\d+)\}", response)
    if match:
        return int(match.group(1))
    # Step 2: any digit sequence (take last occurrence)
    numbers = re.findall(r"\d+", response)
    if numbers:
        return int(numbers[-1])
    # Step 3: spelled-out number word (e.g. "four objects")
    lower = response.lower()
    for word, val in WORD_TO_INT.items():
        if re.search(rf"\b{word}\b", lower):
            return val
    return 0


def select_qwen_model_class(model_id):
    from transformers import AutoModelForCausalLM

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


def infer_candidate_counts_from_results(items):
    counts = sorted({int(item["true_count"]) for item in items if "true_count" in item})
    if not counts:
        counts = sorted({int(item["count"]) for item in items if "count" in item})
    if not counts:
        raise ValueError("Could not infer candidate counts from the results file.")
    return counts


def build_entropy_detector_results(
    model,
    io_obj,
    model_family,
    items,
    id_to_image,
    max_new_tokens,
):
    candidate_counts = infer_candidate_counts_from_results(items)
    candidate_token_map = build_candidate_token_map(io_obj, candidate_counts)
    budget_k = sum(int(item.get("predicted_error", 0)) for item in items)

    scored_rows = []
    missing_image_rows = []
    failed_samples = []

    print("\nScoring entropy/logits baseline on the same evaluation subset...")
    print(f"Candidate counts: {candidate_counts}")
    print(f"Budget-matched intervention count K: {budget_k}")

    for item in tqdm(items, desc="Entropy detector scoring"):
        sample_id = item["id"]
        image_path = id_to_image.get(sample_id)
        true_count = int(item.get("true_count", item.get("count", 0)))
        question = item.get("question", BASE_QUESTION)
        saved_response = item.get("model_response", "")
        parsed_saved_count = parse_response(saved_response)
        ground_truth = int(item.get("ground_truth", parsed_saved_count == true_count))
        true_error = int(item.get("true_error", 1 - ground_truth))

        base_row = {
            "id": sample_id,
            "question": question,
            "ground_truth": ground_truth,
            "true_error": true_error,
            "model_response": saved_response,
            "true_count": true_count,
            "baseline_type": "entropy_count_logits",
            "candidate_counts": candidate_counts,
        }

        if not image_path:
            missing_image_rows.append(
                {
                    **base_row,
                    "entropy": -1.0,
                    "confidence": 1.0,
                    "count_distribution": {},
                    "rescored_response": "",
                    "response_match": False,
                    "predicted_error": 0,
                    "prediction": 1,
                    "selected_rank": None,
                    "scoring_status": "missing_image",
                }
            )
            continue

        try:
            score_result = score_sample(
                model_family=model_family,
                model=model,
                io_obj=io_obj,
                image_path=image_path,
                question=question,
                candidate_token_map=candidate_token_map,
                max_new_tokens=max_new_tokens,
            )
        except Exception as exc:
            failed_samples.append({"id": sample_id, "error": str(exc)})
            continue

        entropy = float(score_result["entropy"])
        scored_rows.append(
            {
                **base_row,
                "entropy": entropy,
                "confidence": float(max(0.0, min(1.0, 1.0 - entropy))),
                "count_distribution": score_result["count_distribution"],
                "rescored_response": score_result["rescored_response"],
                "response_match": normalize_text(score_result["rescored_response"]) == normalize_text(saved_response),
                "scoring_status": "ok",
            }
        )

    if failed_samples:
        raise RuntimeError(
            f"Entropy/logits scoring failed for {len(failed_samples)} samples. "
            f"First failure: {failed_samples[0]['id']} -> {failed_samples[0]['error']}"
        )

    if not scored_rows and not missing_image_rows:
        raise RuntimeError("No samples were available for entropy/logits scoring.")

    effective_k = min(budget_k, len(scored_rows))
    if effective_k < budget_k:
        print(
            f"[WARN] Only {len(scored_rows)} samples were scoreable, so K was clamped from "
            f"{budget_k} to {effective_k}."
        )

    ranked_rows = sorted(scored_rows, key=lambda row: (-row["entropy"], row["id"]))
    for rank, row in enumerate(ranked_rows, start=1):
        predicted_error = 1 if rank <= effective_k else 0
        row["selected_rank"] = rank
        row["predicted_error"] = predicted_error
        row["prediction"] = 0 if predicted_error == 1 else 1

    output_rows = sorted(ranked_rows + missing_image_rows, key=lambda row: row["id"])
    wrong_entropies = [row["entropy"] for row in ranked_rows if row["true_error"] == 1]
    correct_entropies = [row["entropy"] for row in ranked_rows if row["true_error"] == 0]
    metrics = compute_binary_metrics(output_rows)
    mismatches = [row for row in ranked_rows if not row["response_match"]]

    print("\n--- Entropy Detector Summary ---")
    print(f"Scored rows: {len(output_rows)}")
    print(f"Missing-image rows kept unflagged: {len(missing_image_rows)}")
    print(f"Flagged rows: {sum(row['predicted_error'] for row in output_rows)} / {len(output_rows)}")
    if wrong_entropies:
        print(f"Mean entropy (wrong first-pass samples):   {sum(wrong_entropies) / len(wrong_entropies):.4f}")
    if correct_entropies:
        print(f"Mean entropy (correct first-pass samples): {sum(correct_entropies) / len(correct_entropies):.4f}")
    print(
        "Flagging metrics against true_error: "
        f"precision={metrics['precision']:.4f} "
        f"recall={metrics['recall']:.4f} "
        f"f1={metrics['f1']:.4f}"
    )
    print(f"Response mismatches vs saved model_response: {len(mismatches)} / {len(ranked_rows)}")

    return output_rows


def print_method_comparison(probe_metrics, entropy_metrics):
    print("\n=== Self-Correction Comparison: Probe vs Entropy ===")
    for msg_type, probe_row in probe_metrics.items():
        entropy_row = entropy_metrics.get(msg_type)
        if entropy_row is None:
            continue
        print(f"\nMessage type: {msg_type}")
        print("Method           Acc Before   Acc After   Delta      Intervention")
        print(
            f"Probe-guided     {probe_row['accuracy_before']:.2%}      "
            f"{probe_row['accuracy_after']:.2%}     {probe_row['delta_accuracy']:+.2%}    "
            f"{probe_row['intervention_count']}/{probe_row['total_samples']}"
        )
        print(
            f"Entropy-guided   {entropy_row['accuracy_before']:.2%}      "
            f"{entropy_row['accuracy_after']:.2%}     {entropy_row['delta_accuracy']:+.2%}    "
            f"{entropy_row['intervention_count']}/{entropy_row['total_samples']}"
        )
        print(
            "Probe-guided: "
            f"TP correction={probe_row['tp_correction_rate']:.2%}, "
            f"FP preservation={probe_row['fp_preservation_rate']:.2%}"
        )
        print(
            "Entropy-guided: "
            f"TP correction={entropy_row['tp_correction_rate']:.2%}, "
            f"FP preservation={entropy_row['fp_preservation_rate']:.2%}"
        )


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
            enable_thinking=False,  # disable reasoning tokens for reproducibility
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
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,  # greedy decoding
        )
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return output_text


def generate_internvl_response(model, tokenizer, image_path, prior_response, message, question, max_new_tokens=512):
    query = (
        f"<image>\n"
        f"{question}\n"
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
            item_question = item.get("question", BASE_QUESTION)
            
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
                            {"type": "text", "text": item_question},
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
                    question=item_question,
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
    config=None,
    save_outputs=True,
    summary_label="Detector-Guided",
):
    correction_messages = get_correction_messages()

    if message_type_arg == "-1":
        messages_to_run = correction_messages
    else:
        msg = correction_messages.get(message_type_arg, correction_messages.get("custom", "custom"))
        messages_to_run = {message_type_arg: msg}

    base_dir = output_dir_arg if output_dir_arg else os.path.dirname(results_file_path)
    input_filename = os.path.basename(results_file_path)
    input_stem = os.path.splitext(input_filename)[0]
    if save_outputs and base_dir:
        os.makedirs(base_dir, exist_ok=True)

    count_tp = len(tp_items)
    count_fp = len(fp_items)
    count_tn = len(tn_items)
    count_fn = len(fn_items)
    total_samples = count_tp + count_fp + count_tn + count_fn

    accuracy_before = (count_tn + count_fp) / total_samples if total_samples > 0 else 0
    all_metrics = {}  # keyed by msg_type, returned for --all mode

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
        delta_accuracy = accuracy_after - accuracy_before

        report_path = None
        if save_outputs:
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
                    "delta_accuracy": delta_accuracy,
                    "tp_correction_rate": tp_results["correction_rate"],
                    "fp_preservation_rate": fp_results["correction_rate"],
                    "intervention_rate": (count_tp + count_fp) / total_samples if total_samples > 0 else 0,
                },
                "true_positives_correction": tp_results["details"],
                "false_positives_correction": fp_results["details"],
                "config": config,
            }

            with open(output_path, "w") as f:
                json.dump(save_data, f, indent=2)
            print(f"Saved detailed results to {output_path}")

            report_dir_name = f"report_{msg_type}_{input_stem}"
            report_dir = os.path.join(base_dir, report_dir_name) if base_dir else report_dir_name
            os.makedirs(report_dir, exist_ok=True)

            run_analysis_report(results, report_dir)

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
                f.write(f"  - ΔAccuracy: {delta_accuracy:+.2%}\n")
                f.write(f"  - Base Correct (TN): {count_tn}\n")
                f.write(f"  - Preserved False Alarms: {preserved_fp}/{count_fp}\n")
                f.write(f"  - Corrected Errors: {corrected_tp}/{count_tp}\n")
                f.write(f"  - Intervention Rate: {(count_tp + count_fp) / total_samples:.1%} ({count_tp + count_fp}/{total_samples})\n")

            print(f"Analysis report updated at {report_path}")

        # Stdout summary — mirrors naive/random-K format for easy log comparison
        print(f"\n--- {summary_label} Results ({msg_type}) ---")
        print(f"Intervention rate: {count_tp + count_fp}/{total_samples} "
              f"({(count_tp + count_fp) / total_samples:.1%}) | TP={count_tp} FP={count_fp}")
        print(f"Accuracy before:   {accuracy_before:.2%} ({count_tn + count_fp}/{total_samples})")
        print(f"Accuracy after:    {accuracy_after:.2%} ({count_tn + preserved_fp + corrected_tp}/{total_samples})")
        print(f"ΔAccuracy:         {delta_accuracy:+.2%}")
        print(f"  TP correction rate:     {tp_results['correction_rate']:.2%} ({corrected_tp}/{count_tp})")
        print(f"  FP preservation rate:   {fp_results['correction_rate']:.2%} ({preserved_fp}/{count_fp})")

        all_metrics[msg_type] = {
            "accuracy_before": accuracy_before,
            "accuracy_after": accuracy_after,
            "delta_accuracy": delta_accuracy,
            "tp_correction_rate": tp_results["correction_rate"],
            "fp_preservation_rate": fp_results["correction_rate"],
            "intervention_count": count_tp + count_fp,
            "total_samples": total_samples,
            "report_path": report_path,
        }

    return all_metrics


def evaluate_naive_correction(
    model,
    io_obj,
    model_family,
    all_items,
    id_to_image,
    results_file_path,
    message_type_arg,
    output_dir_arg="",
    config=None,
):
    """Naive self-correction baseline: re-prompt EVERY sample, no detector."""
    correction_messages = get_correction_messages()

    if message_type_arg == "-1":
        messages_to_run = correction_messages
    else:
        msg = correction_messages.get(message_type_arg, correction_messages.get("custom", "custom"))
        messages_to_run = {message_type_arg: msg}

    base_dir = output_dir_arg if output_dir_arg else os.path.dirname(results_file_path)
    if base_dir:
        os.makedirs(base_dir, exist_ok=True)

    # Split by ground truth for analysis
    originally_wrong = [item for item in all_items if item["true_error"] == 1]
    originally_correct = [item for item in all_items if item["true_error"] == 0]
    total_samples = len(all_items)

    accuracy_before = len(originally_correct) / total_samples if total_samples > 0 else 0
    naive_metrics = {}  # keyed by msg_type, returned for --all mode

    for msg_type, msg_content in messages_to_run.items():
        print(f"\n=== Naive Baseline: Running for Message Type: {msg_type} ===")
        print(f"Re-prompting ALL {total_samples} samples (no detector)")

        print("\n--- Re-prompting originally WRONG samples ---")
        wrong_results = evaluate_vision_correction(
            model, io_obj, model_family, originally_wrong,
            msg_type, msg_content, id_to_image,
        )

        print("\n--- Re-prompting originally CORRECT samples ---")
        correct_results = evaluate_vision_correction(
            model, io_obj, model_family, originally_correct,
            msg_type, msg_content, id_to_image,
        )

        corrected_wrong = wrong_results["corrected"]
        preserved_correct = correct_results["corrected"]
        flipped_correct = len(originally_correct) - preserved_correct
        still_wrong = len(originally_wrong) - corrected_wrong

        accuracy_after = (corrected_wrong + preserved_correct) / total_samples if total_samples > 0 else 0

        print(f"\n--- Naive Baseline Results ({msg_type}) ---")
        print(f"Accuracy before: {accuracy_before:.2%} ({len(originally_correct)}/{total_samples})")
        print(f"Accuracy after:  {accuracy_after:.2%} ({corrected_wrong + preserved_correct}/{total_samples})")
        print(f"  Corrected wrong answers: {corrected_wrong}/{len(originally_wrong)}")
        print(f"  Preserved correct answers: {preserved_correct}/{len(originally_correct)}")
        print(f"  Flipped correct→wrong: {flipped_correct}/{len(originally_correct)}")
        print(f"  Still wrong after re-prompt: {still_wrong}/{len(originally_wrong)}")

        # Save with compatible schema.
        # Include a slug from the source results file so that naive runs for different
        # model/dataset combinations don't overwrite each other inside the same seed dir.
        input_stem = os.path.splitext(os.path.basename(results_file_path))[0]
        output_filename = f"self_correction_results__msg_{msg_type}__source_naive_baseline_{input_stem}.json"
        output_path = os.path.join(base_dir, output_filename) if base_dir else output_filename

        save_data = {
            "message_type": msg_type,
            "source_file": f"naive_baseline_{input_stem}",
            "baseline_type": "naive",
            "counts": {
                "originally_wrong": len(originally_wrong),
                "originally_correct": len(originally_correct),
                "total": total_samples,
            },
            "metrics": {
                "accuracy_before": accuracy_before,
                "accuracy_after": accuracy_after,
                "wrong_correction_rate": wrong_results["correction_rate"],
                "correct_preservation_rate": correct_results["correction_rate"],
                "correct_flip_rate": flipped_correct / len(originally_correct) if originally_correct else 0,
            },
            "originally_wrong_correction": wrong_results["details"],
            "originally_correct_correction": correct_results["details"],
            "config": config,
        }

        with open(output_path, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"Saved naive baseline results to {output_path}")

        naive_metrics[msg_type] = {
            "accuracy_before": accuracy_before,
            "accuracy_after": accuracy_after,
            "delta_accuracy": accuracy_after - accuracy_before,
            "wrong_correction_rate": wrong_results["correction_rate"],
            "correct_preservation_rate": correct_results["correction_rate"],
            "intervention_count": total_samples,
            "total_samples": total_samples,
        }

    return naive_metrics


def evaluate_random_k_correction(
    model,
    io_obj,
    model_family,
    all_items,
    k,
    id_to_image,
    results_file_path,
    message_type_arg,
    output_dir_arg="",
    seed=42,
    config=None,
):
    """Random-K baseline: re-prompt exactly K randomly-chosen samples.

    K should be set to the detector's intervention count (len(tp) + len(fp))
    so this baseline is budget-matched to the detector-guided approach.
    Items are chosen with a fixed seed for reproducibility.
    """
    correction_messages = get_correction_messages()

    if message_type_arg == "-1":
        messages_to_run = correction_messages
    else:
        msg = correction_messages.get(message_type_arg, correction_messages.get("custom", "custom"))
        messages_to_run = {message_type_arg: msg}

    base_dir = output_dir_arg if output_dir_arg else os.path.dirname(results_file_path)
    if base_dir:
        os.makedirs(base_dir, exist_ok=True)

    total_samples = len(all_items)
    k = min(k, total_samples)  # clamp so we never ask for more than available

    # Reproducible random selection — use a separate RNG seeded from args.seed so
    # the global random state (used elsewhere) is not disturbed.
    rng = random.Random(seed)
    intervened_ids = set(item["id"] for item in rng.sample(all_items, k))

    intervened = [item for item in all_items if item["id"] in intervened_ids]
    not_intervened = [item for item in all_items if item["id"] not in intervened_ids]

    # Ground-truth split of the intervened set
    intervened_wrong = [item for item in intervened if item["true_error"] == 1]
    intervened_correct = [item for item in intervened if item["true_error"] == 0]

    # Accuracy before is computed over the whole test set
    originally_correct_count = sum(1 for item in all_items if item["true_error"] == 0)
    accuracy_before = originally_correct_count / total_samples if total_samples > 0 else 0

    input_stem = os.path.splitext(os.path.basename(results_file_path))[0]
    rk_metrics = {}  # keyed by msg_type, returned for --all mode

    for msg_type, msg_content in messages_to_run.items():
        print(f"\n=== Random-K Baseline: Running for Message Type: {msg_type} ===")
        print(f"Re-prompting {k}/{total_samples} randomly selected samples (budget-matched)")
        print(f"  Of those: {len(intervened_wrong)} truly wrong, {len(intervened_correct)} truly correct")

        print("\n--- Re-prompting randomly-selected WRONG samples ---")
        wrong_results = evaluate_vision_correction(
            model, io_obj, model_family, intervened_wrong,
            msg_type, msg_content, id_to_image,
        )

        print("\n--- Re-prompting randomly-selected CORRECT samples ---")
        correct_results = evaluate_vision_correction(
            model, io_obj, model_family, intervened_correct,
            msg_type, msg_content, id_to_image,
        )

        corrected_wrong = wrong_results["corrected"]
        preserved_correct = correct_results["corrected"]
        flipped_correct = len(intervened_correct) - preserved_correct

        # Samples not intervened keep their original correctness label
        not_intervened_correct = sum(1 for item in not_intervened if item["true_error"] == 0)

        accuracy_after = (
            corrected_wrong + preserved_correct + not_intervened_correct
        ) / total_samples if total_samples > 0 else 0

        print(f"\n--- Random-K Baseline Results ({msg_type}) ---")
        print(f"Budget K: {k} / {total_samples} ({k / total_samples:.1%} intervention rate)")
        print(f"Accuracy before: {accuracy_before:.2%} ({originally_correct_count}/{total_samples})")
        print(f"Accuracy after:  {accuracy_after:.2%}")
        print(f"  Corrected wrong (of intervened):  {corrected_wrong}/{len(intervened_wrong)}")
        print(f"  Preserved correct (of intervened): {preserved_correct}/{len(intervened_correct)}")
        print(f"  Flipped correct→wrong:            {flipped_correct}/{len(intervened_correct)}")
        print(f"  Not intervened (kept original):   {len(not_intervened)} samples")

        output_filename = f"self_correction_results__msg_{msg_type}__source_random_k_{input_stem}.json"
        output_path = os.path.join(base_dir, output_filename) if base_dir else output_filename

        save_data = {
            "message_type": msg_type,
            "source_file": f"random_k_{input_stem}",
            "baseline_type": "random_k",
            "k": k,
            "intervention_rate": k / total_samples if total_samples > 0 else 0,
            "random_seed": seed,
            "counts": {
                "total": total_samples,
                "intervened": k,
                "not_intervened": total_samples - k,
                "intervened_wrong": len(intervened_wrong),
                "intervened_correct": len(intervened_correct),
            },
            "metrics": {
                "accuracy_before": accuracy_before,
                "accuracy_after": accuracy_after,
                "delta_accuracy": accuracy_after - accuracy_before,
                "wrong_correction_rate": wrong_results["correction_rate"],
                "correct_preservation_rate": correct_results["correction_rate"],
                "correct_flip_rate": flipped_correct / len(intervened_correct) if intervened_correct else 0,
            },
            "intervened_wrong_correction": wrong_results["details"],
            "intervened_correct_correction": correct_results["details"],
            "config": config,
        }

        with open(output_path, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"Saved Random-K baseline results to {output_path}")

        rk_metrics[msg_type] = {
            "accuracy_before": accuracy_before,
            "accuracy_after": accuracy_after,
            "delta_accuracy": accuracy_after - accuracy_before,
            "wrong_correction_rate": wrong_results["correction_rate"],
            "correct_preservation_rate": correct_results["correction_rate"],
            "intervention_count": k,
            "total_samples": total_samples,
            "intervention_rate": k / total_samples if total_samples > 0 else 0,
        }

    return rk_metrics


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
    parser.add_argument(
        "--naive",
        action="store_true",
        help="Naive baseline: re-prompt ALL samples regardless of detector predictions",
    )
    parser.add_argument(
        "--random_k",
        action="store_true",
        help=(
            "Random-K baseline: re-prompt exactly K randomly-chosen samples, where K is "
            "derived from the detector's intervention count (TP+FP). "
            "Budget-matched comparison to detector-guided correction."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="run_all",
        help=(
            "Run ALL correction modes in sequence under a single model load: "
            "(1) detector-guided, (2) naive always-reprompt, (3) random-K budget-matched. "
            "Equivalent to passing -1 in run_pipeline.sh."
        ),
    )
    parser.add_argument(
        "--compare_entropy",
        action="store_true",
        help=(
            "Run only two methods in one model load: "
            "(1) probe-guided correction from --results_file and "
            "(2) logits/entropy-guided correction with the same intervention budget. "
            "This mode prints stats only and does not write self-correction result files."
        ),
    )
    parser.add_argument(
        "--entropy_max_new_tokens",
        type=int,
        default=8,
        help="Maximum generated tokens when rescoring first-pass outputs for the entropy/logits baseline.",
    )
    args = parser.parse_args()

    if args.compare_entropy and (args.naive or args.random_k or args.run_all):
        parser.error("--compare_entropy cannot be combined with --naive, --random_k, or --all.")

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
            from transformers import AutoProcessor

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

    if args.compare_entropy:
        print("\n*** COMPARISON MODE: probe-guided vs entropy/logits-guided ***")
        tp_items, fp_items, tn_items, fn_items = categorize_results(results)

        print("\n[1/2] Probe-guided correction")
        probe_metrics = evaluate_detector_guided_correction(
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
            config=vars(args),
            save_outputs=False,
            summary_label="Probe-Guided",
        )

        print("\n[2/2] Entropy/logits-guided correction")
        entropy_results = build_entropy_detector_results(
            model=model,
            io_obj=io_obj,
            model_family=model_family,
            items=results,
            id_to_image=id_to_image,
            max_new_tokens=args.entropy_max_new_tokens,
        )
        entropy_tp, entropy_fp, entropy_tn, entropy_fn = categorize_results(entropy_results)
        entropy_metrics = evaluate_detector_guided_correction(
            model=model,
            io_obj=io_obj,
            model_family=model_family,
            tp_items=entropy_tp,
            fp_items=entropy_fp,
            tn_items=entropy_tn,
            fn_items=entropy_fn,
            id_to_image=id_to_image,
            results_file_path=args.results_file,
            message_type_arg=args.message_type,
            output_dir_arg=args.output_dir,
            config=vars(args),
            save_outputs=False,
            summary_label="Entropy-Guided",
        )
        print_method_comparison(probe_metrics, entropy_metrics)
    elif args.run_all:
        # ── Full suite: one model load, all three modes ───────────────────────
        print("\n*** ALL MODES: detector-guided → naive → random-K ***")
        tp_items, fp_items, tn_items, fn_items = categorize_results(results)
        k = len(tp_items) + len(fp_items)

        print("\n[1/3] Detector-Guided Correction")
        guided_metrics = evaluate_detector_guided_correction(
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
            config=vars(args),
        )

        print("\n[2/3] Naive Baseline (Always Re-prompt)")
        naive_metrics = evaluate_naive_correction(
            model=model,
            io_obj=io_obj,
            model_family=model_family,
            all_items=results,
            id_to_image=id_to_image,
            results_file_path=args.results_file,
            message_type_arg=args.message_type,
            output_dir_arg=args.output_dir,
            config=vars(args),
        )

        print(f"\n[3/3] Random-K Baseline (K={k}, budget-matched)")
        rk_metrics = evaluate_random_k_correction(
            model=model,
            io_obj=io_obj,
            model_family=model_family,
            all_items=results,
            k=k,
            id_to_image=id_to_image,
            results_file_path=args.results_file,
            message_type_arg=args.message_type,
            output_dir_arg=args.output_dir,
            seed=args.seed,
            config=vars(args),
        )

        # ── Write unified baseline comparison to each message-type report ────
        for msg_type in guided_metrics:
            gm = guided_metrics.get(msg_type, {})
            nm = naive_metrics.get(msg_type, {})
            rm = rk_metrics.get(msg_type, {})
            report_path = gm.get("report_path")
            if not report_path:
                continue
            with open(report_path, "a") as f:
                f.write("\n\n---\n\n## Baseline Comparison\n\n")
                f.write("> All three methods compared head-to-head for message type `"
                        f"{msg_type}`. Guided and Random-K share the same intervention "
                        f"budget ({gm.get('intervention_count', '?')}/{gm.get('total_samples', '?')} samples).\n\n")
                f.write("| Method | Acc Before | Acc After | ΔAcc | Intervention Rate |\n")
                f.write("|---|---|---|---|---|\n")
                f.write(
                    f"| **Detector-Guided** "
                    f"| {gm.get('accuracy_before', 0):.2%} "
                    f"| {gm.get('accuracy_after', 0):.2%} "
                    f"| {gm.get('delta_accuracy', 0):+.2%} "
                    f"| {gm.get('intervention_count', 0)}/{gm.get('total_samples', 0)} "
                    f"({gm.get('intervention_count', 0) / gm.get('total_samples', 1):.1%}) |\n"
                )
                f.write(
                    f"| Random-K (budget-matched) "
                    f"| {rm.get('accuracy_before', 0):.2%} "
                    f"| {rm.get('accuracy_after', 0):.2%} "
                    f"| {rm.get('delta_accuracy', 0):+.2%} "
                    f"| {rm.get('intervention_count', 0)}/{rm.get('total_samples', 0)} "
                    f"({rm.get('intervention_rate', 0):.1%}) |\n"
                )
                f.write(
                    f"| Naive (always re-prompt) "
                    f"| {nm.get('accuracy_before', 0):.2%} "
                    f"| {nm.get('accuracy_after', 0):.2%} "
                    f"| {nm.get('delta_accuracy', 0):+.2%} "
                    f"| {nm.get('total_samples', 0)}/{nm.get('total_samples', 0)} (100.0%) |\n"
                )
                f.write("\n### Additional Metrics\n\n")
                f.write("| Metric | Detector-Guided | Random-K | Naive |\n")
                f.write("|---|---|---|---|\n")
                f.write(
                    f"| TP / Wrong correction rate "
                    f"| {gm.get('tp_correction_rate', 0):.2%} "
                    f"| {rm.get('wrong_correction_rate', 0):.2%} "
                    f"| {nm.get('wrong_correction_rate', 0):.2%} |\n"
                )
                f.write(
                    f"| FP / Correct preservation rate "
                    f"| {gm.get('fp_preservation_rate', 0):.2%} "
                    f"| {rm.get('correct_preservation_rate', 0):.2%} "
                    f"| {nm.get('correct_preservation_rate', 0):.2%} |\n"
                )
            print(f"Baseline comparison appended to {report_path}")

    elif args.naive:
        print("\n*** NAIVE BASELINE MODE: Re-prompting ALL samples ***")
        evaluate_naive_correction(
            model=model,
            io_obj=io_obj,
            model_family=model_family,
            all_items=results,
            id_to_image=id_to_image,
            results_file_path=args.results_file,
            message_type_arg=args.message_type,
            output_dir_arg=args.output_dir,
            config=vars(args),
        )
    elif args.random_k:
        tp_items, fp_items, tn_items, fn_items = categorize_results(results)
        k = len(tp_items) + len(fp_items)
        print(f"\n*** RANDOM-K BASELINE MODE: Re-prompting {k} randomly-chosen samples ***")
        evaluate_random_k_correction(
            model=model,
            io_obj=io_obj,
            model_family=model_family,
            all_items=results,
            k=k,
            id_to_image=id_to_image,
            results_file_path=args.results_file,
            message_type_arg=args.message_type,
            output_dir_arg=args.output_dir,
            seed=args.seed,
            config=vars(args),
        )
    else:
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
            config=vars(args),
        )


if __name__ == "__main__":
    main()
