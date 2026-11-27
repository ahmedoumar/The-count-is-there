import argparse
import contextlib
import json
import math
import os
import random
import re
import sys
import types

import torch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable

from counting_vlm_backend import (
    MODEL_FAMILY_INTERNVL,
    MODEL_FAMILY_QWEN,
    build_internvl_pixel_values,
    detect_model_family,
    get_model_device,
    load_internvl_model_and_tokenizer,
    normalize_model_tag,
    resolve_counting_image_path,
)

try:
    from qwen_vl_utils import process_vision_info

    HAS_QWEN_UTILS = True
except ImportError:
    process_vision_info = None
    HAS_QWEN_UTILS = False


SYSTEM_PROMPT = "You are a helpful assistant. Output only the final count in the format {count}."
BASE_QUESTION = "How many object(s) are in this image? Answer:"
INTERNVL_QUERY = (
    "<image>\n"
    "How many object(s) are in this image? "
    "Output only the final count in the format {count}."
)

WORD_TO_INT = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_response(response):
    if not isinstance(response, str):
        return 0
    match = re.search(r"\{(\d+)\}", response)
    if match:
        return int(match.group(1))
    numbers = re.findall(r"\d+", response)
    if numbers:
        return int(numbers[-1])
    lower = response.lower()
    for word, val in WORD_TO_INT.items():
        if re.search(rf"\b{word}\b", lower):
            return val
    return 0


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


def select_qwen_model_class(model_id):
    from transformers import AutoModelForCausalLM

    if "Qwen3" in model_id:
        try:
            from transformers import Qwen3VLForConditionalGeneration

            return Qwen3VLForConditionalGeneration
        except ImportError:
            return AutoModelForCausalLM
    if "Qwen2.5" in model_id:
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration

            return Qwen2_5_VLForConditionalGeneration
        except ImportError:
            return AutoModelForCausalLM
    if "Qwen2" in model_id:
        try:
            from transformers import Qwen2VLForConditionalGeneration

            return Qwen2VLForConditionalGeneration
        except ImportError:
            return AutoModelForCausalLM
    return AutoModelForCausalLM


def load_qwen_model_and_processor(model_id):
    from transformers import AutoProcessor

    model_class = select_qwen_model_class(model_id)
    has_cuda = torch.cuda.is_available()
    model = model_class.from_pretrained(
        model_id,
        dtype="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto" if has_cuda else None,
    )
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    return model, processor


def normalize_text(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def build_qwen_messages(image_path, question=None):
    prompt = question if question else BASE_QUESTION
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def build_internvl_query(question=None):
    if question:
        return f"<image>\n{question} Output only the final count in the format {{count}}."
    return INTERNVL_QUERY


def build_qwen_inputs(model, processor, messages):
    is_qwen3 = "Qwen3" in model.__class__.__name__
    if is_qwen3:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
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
    return inputs.to(get_model_device(model))


def get_text_tokenizer(io_obj):
    tokenizer = getattr(io_obj, "tokenizer", None)
    return tokenizer if tokenizer is not None else io_obj


def decode_sequences(io_obj, sequences):
    if isinstance(sequences, torch.Tensor) and sequences.dim() == 1:
        sequences = sequences.unsqueeze(0)
    if isinstance(sequences, torch.Tensor):
        sequences = sequences.detach().cpu()
    return io_obj.batch_decode(
        sequences,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def find_count_digit_step(io_obj, generated_ids):
    if isinstance(generated_ids, torch.Tensor):
        generated_ids = generated_ids.detach().cpu()
    prefix_texts = []
    for idx in range(1, generated_ids.shape[-1] + 1):
        prefix = generated_ids[:idx].unsqueeze(0)
        prefix_text = decode_sequences(io_obj, prefix)[0]
        prefix_texts.append(prefix_text)
        if re.search(r"\d", prefix_text):
            return idx - 1, prefix_texts
    return None, prefix_texts


def encode_candidate_token(tokenizer, text):
    try:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(token_ids) != 1:
        raise ValueError(
            f"Candidate count '{text}' tokenizes to {len(token_ids)} tokens under "
            f"{type(tokenizer).__name__}; single-token digit scoring is required."
        )
    return token_ids[0]


def build_candidate_token_map(io_obj, candidate_counts):
    tokenizer = get_text_tokenizer(io_obj)
    return {count: encode_candidate_token(tokenizer, str(count)) for count in candidate_counts}


def normalized_entropy(probs):
    if probs.numel() <= 1:
        return 0.0
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
    return entropy / math.log(probs.numel())


def candidate_distribution_from_logits(logits, candidate_token_map):
    token_ids = [candidate_token_map[count] for count in sorted(candidate_token_map)]
    candidate_logits = logits[token_ids]
    probs = torch.softmax(candidate_logits, dim=0)
    entropy = normalized_entropy(probs)
    distribution = {
        str(count): float(prob)
        for count, prob in zip(sorted(candidate_token_map), probs.detach().cpu().tolist())
    }
    return entropy, distribution


def extract_generated_ids(generate_output):
    num_generated = len(generate_output.scores)
    if num_generated <= 0:
        raise ValueError("Generation produced no new tokens; cannot score entropy.")
    return generate_output.sequences[:, -num_generated:]


def score_qwen_sample(model, processor, image_path, question, candidate_token_map, max_new_tokens):
    messages = build_qwen_messages(image_path=image_path, question=question)
    inputs = build_qwen_inputs(model=model, processor=processor, messages=messages)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=True,
            output_scores=True,
        )
    generated_ids = extract_generated_ids(generated)
    step_idx, _ = find_count_digit_step(processor, generated_ids[0])
    if step_idx is None:
        raise ValueError("No digit token found in generated response.")
    output_text = decode_sequences(processor, generated_ids)[0]
    entropy, distribution = candidate_distribution_from_logits(
        logits=generated.scores[step_idx][0],
        candidate_token_map=candidate_token_map,
    )
    return {
        "rescored_response": output_text,
        "entropy": entropy,
        "count_distribution": distribution,
    }


@contextlib.contextmanager
def capture_internvl_generate_outputs(model):
    capture_state = {"result": None, "depth": 0}
    patched = []

    def patch_method(obj, method_name):
        if obj is None or not hasattr(obj, method_name):
            return

        had_instance_attr = method_name in getattr(obj, "__dict__", {})
        original_instance_attr = obj.__dict__.get(method_name) if had_instance_attr else None
        original_bound = getattr(obj, method_name)

        def wrapper(self, *args, **kwargs):
            outermost = capture_state["depth"] == 0
            capture_state["depth"] += 1
            try:
                if outermost:
                    kwargs.setdefault("output_scores", True)
                    kwargs.setdefault("return_dict_in_generate", True)
                    kwargs.setdefault("do_sample", False)
                result = original_bound(*args, **kwargs)
                if outermost and hasattr(result, "sequences") and hasattr(result, "scores"):
                    capture_state["result"] = result
                    return result.sequences
                return result
            finally:
                capture_state["depth"] -= 1

        setattr(obj, method_name, types.MethodType(wrapper, obj))
        patched.append((obj, method_name, had_instance_attr, original_instance_attr))

    patch_method(model, "generate")
    patch_method(getattr(model, "language_model", None), "generate")

    try:
        yield capture_state
    finally:
        for obj, method_name, had_instance_attr, original_instance_attr in reversed(patched):
            if had_instance_attr:
                setattr(obj, method_name, original_instance_attr)
            else:
                delattr(obj, method_name)


def score_internvl_sample(model, tokenizer, image_path, question, candidate_token_map, max_new_tokens):
    pixel_values = build_internvl_pixel_values(
        image_path=image_path,
        device=get_model_device(model),
        dtype=torch.bfloat16 if get_model_device(model).type == "cuda" else torch.float32,
    )
    query = build_internvl_query(question=question)
    generation_config = {"max_new_tokens": max_new_tokens, "do_sample": False}

    with capture_internvl_generate_outputs(model) as capture_state:
        output_text = model.chat(tokenizer, pixel_values, query, generation_config)

    if isinstance(output_text, tuple):
        output_text = output_text[0]
    generate_output = capture_state["result"]
    if generate_output is None:
        raise ValueError("Failed to capture InternVL generation scores.")

    generated_ids = extract_generated_ids(generate_output)
    step_idx, _ = find_count_digit_step(tokenizer, generated_ids[0])
    if step_idx is None:
        raise ValueError("No digit token found in generated response.")

    entropy, distribution = candidate_distribution_from_logits(
        logits=generate_output.scores[step_idx][0],
        candidate_token_map=candidate_token_map,
    )
    return {
        "rescored_response": output_text,
        "entropy": entropy,
        "count_distribution": distribution,
    }


def infer_candidate_counts(items):
    counts = sorted({int(item["count"]) for item in items if "count" in item})
    if not counts:
        raise ValueError("Could not infer candidate counts from the responses file.")
    return counts


def load_budget_rows(path):
    with open(path, "r") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in budget file {path}, found {type(rows).__name__}.")
    return rows


def derive_k_from_budget_rows(rows):
    return sum(int(item.get("predicted_error", 0)) for item in rows)


def align_items_with_budget_rows(response_items, budget_rows):
    response_by_id = {item["id"]: item for item in response_items if "id" in item}
    aligned = []
    missing = []
    for row in budget_rows:
        sample_id = row.get("id")
        item = response_by_id.get(sample_id)
        if item is None:
            missing.append(sample_id)
            continue
        aligned.append(item)
    return aligned, missing


def compute_binary_metrics(items):
    tp = sum(1 for item in items if item["predicted_error"] == 1 and item["true_error"] == 1)
    fp = sum(1 for item in items if item["predicted_error"] == 1 and item["true_error"] == 0)
    fn = sum(1 for item in items if item["predicted_error"] == 0 and item["true_error"] == 1)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def default_output_file(args):
    model_tag = normalize_model_tag(args.model_id)
    dataset_slug = os.path.basename(os.path.normpath(args.data_dir))
    if args.budget_from_results_file:
        source_stem = os.path.splitext(os.path.basename(args.budget_from_results_file))[0]
    else:
        source_stem = "manual_k"
    return os.path.join(
        os.path.dirname(args.responses_file),
        f"error_detector_detailed_results_entropy_{dataset_slug}_{model_tag}__budget_from_{source_stem}.json",
    )


def load_rows(path):
    with open(path, "r") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {path}, found {type(rows).__name__}.")
    return rows


def score_sample(model_family, model, io_obj, image_path, question, candidate_token_map, max_new_tokens):
    if model_family == MODEL_FAMILY_QWEN:
        return score_qwen_sample(
            model=model,
            processor=io_obj,
            image_path=image_path,
            question=question,
            candidate_token_map=candidate_token_map,
            max_new_tokens=max_new_tokens,
        )
    if model_family == MODEL_FAMILY_INTERNVL:
        return score_internvl_sample(
            model=model,
            tokenizer=io_obj,
            image_path=image_path,
            question=question,
            candidate_token_map=candidate_token_map,
            max_new_tokens=max_new_tokens,
        )
    raise ValueError(f"Unsupported model family: {model_family}")


def main():
    parser = argparse.ArgumentParser(description="Entropy baseline for counting self-correction.")
    parser.add_argument("--model_id", type=str, required=True, help="HuggingFace model ID")
    parser.add_argument("--data_dir", type=str, required=True, help="Dataset directory")
    parser.add_argument("--responses_file", type=str, required=True, help="Path to saved responses JSON")
    parser.add_argument(
        "--budget_from_results_file",
        type=str,
        default="",
        help="Existing detector results JSON used to derive K and test-set IDs",
    )
    parser.add_argument("--output_file", type=str, default="", help="Where to write the detector-compatible JSON")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--question_field",
        type=str,
        default="",
        help="Optional field name for per-sample questions; defaults to item['question'] or the generic prompt.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=8, help="Maximum generated tokens for scoring")
    parser.add_argument("--k", type=int, default=-1, help="Manual intervention budget; overrides budget file if set")
    args = parser.parse_args()

    seed_everything(args.seed)

    response_items = load_rows(args.responses_file)
    budget_rows = []
    missing_budget_ids = []
    if args.budget_from_results_file:
        budget_rows = load_budget_rows(args.budget_from_results_file)
        aligned_items, missing_budget_ids = align_items_with_budget_rows(response_items, budget_rows)
        if not aligned_items:
            raise ValueError(
                "No overlapping IDs between responses_file and budget_from_results_file. "
                "The entropy baseline must score the same evaluation subset as the detector baseline."
            )
        response_items = aligned_items
        k = args.k if args.k >= 0 else derive_k_from_budget_rows(budget_rows)
    elif args.k >= 0:
        k = args.k
    else:
        raise ValueError("Provide either --budget_from_results_file or a non-negative --k.")

    candidate_counts = infer_candidate_counts(response_items)
    output_file = args.output_file if args.output_file else default_output_file(args)
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    model_family = detect_model_family(args.model_id)
    print(f"Detected model family: {model_family}")
    print(f"Loading model: {args.model_id}")
    if model_family == MODEL_FAMILY_QWEN:
        model, io_obj = load_qwen_model_and_processor(args.model_id)
    else:
        model, io_obj = load_internvl_model_and_tokenizer(args.model_id)

    candidate_token_map = build_candidate_token_map(io_obj, candidate_counts)
    print(f"Candidate counts: {candidate_counts}")
    print(f"Intervention budget K: {k}")
    print(f"Scoring {len(response_items)} samples from {args.responses_file}")
    if missing_budget_ids:
        print(
            f"[WARN] {len(missing_budget_ids)} budget IDs were missing from responses_file and were skipped."
        )

    scored_rows = []
    skipped_missing_image = []
    failed_samples = []

    for item in tqdm(response_items, desc="Entropy scoring"):
        image_path = resolve_counting_image_path(item, args.data_dir)
        if image_path is None:
            skipped_missing_image.append(item.get("id"))
            print(f"[WARN] Could not resolve image path for sample {item.get('id')}. Skipping.")
            continue

        if args.question_field:
            question = item.get(args.question_field)
        else:
            question = item.get("question")
        if not question:
            question = BASE_QUESTION

        try:
            score_result = score_sample(
                model_family=model_family,
                model=model,
                io_obj=io_obj,
                image_path=image_path,
                question=question,
                candidate_token_map=candidate_token_map,
                max_new_tokens=args.max_new_tokens,
            )
        except Exception as exc:
            failed_samples.append({"id": item.get("id"), "error": str(exc)})
            print(f"[WARN] Failed to score sample {item.get('id')}: {exc}")
            continue

        saved_response = item.get("model_response", "")
        parsed_saved_count = parse_response(saved_response)
        true_count = int(item["count"])
        ground_truth = 1 if parsed_saved_count == true_count else 0
        true_error = 1 - ground_truth
        entropy = float(score_result["entropy"])

        scored_rows.append(
            {
                "id": item["id"],
                "question": question,
                "ground_truth": ground_truth,
                "true_error": true_error,
                "model_response": saved_response,
                "true_count": true_count,
                "baseline_type": "entropy_count_logits",
                "entropy": entropy,
                "confidence": float(max(0.0, min(1.0, 1.0 - entropy))),
                "count_distribution": score_result["count_distribution"],
                "candidate_counts": candidate_counts,
                "rescored_response": score_result["rescored_response"],
                "response_match": normalize_text(score_result["rescored_response"]) == normalize_text(saved_response),
            }
        )

    if failed_samples:
        raise RuntimeError(
            f"Scoring failed for {len(failed_samples)} samples. "
            f"First failure: {failed_samples[0]['id']} -> {failed_samples[0]['error']}"
        )

    if not scored_rows:
        raise RuntimeError("No samples were successfully scored.")

    k = min(k, len(scored_rows))
    ranked_rows = sorted(scored_rows, key=lambda row: (-row["entropy"], row["id"]))

    for rank, row in enumerate(ranked_rows, start=1):
        predicted_error = 1 if rank <= k else 0
        row["selected_rank"] = rank
        row["predicted_error"] = predicted_error
        row["prediction"] = 0 if predicted_error == 1 else 1

    output_rows = sorted(ranked_rows, key=lambda row: row["id"])
    with open(output_file, "w") as f:
        json.dump(output_rows, f, indent=2)

    wrong_entropies = [row["entropy"] for row in output_rows if row["true_error"] == 1]
    correct_entropies = [row["entropy"] for row in output_rows if row["true_error"] == 0]
    metrics = compute_binary_metrics(output_rows)
    mismatches = [row for row in output_rows if not row["response_match"]]

    print(f"\nSaved entropy baseline results to {output_file}")
    print(f"Scored rows: {len(output_rows)}")
    print(f"Skipped missing-image rows: {len(skipped_missing_image)}")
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
    print(f"Response mismatches vs saved model_response: {len(mismatches)} / {len(output_rows)}")


if __name__ == "__main__":
    main()
