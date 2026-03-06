import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

try:
    from transformers import Qwen2VLForConditionalGeneration

    HAS_QWEN2 = True
except ImportError:
    Qwen2VLForConditionalGeneration = None
    HAS_QWEN2 = False

try:
    from transformers import Qwen2_5_VLForConditionalGeneration

    HAS_QWEN2_5 = True
except ImportError:
    Qwen2_5_VLForConditionalGeneration = None
    HAS_QWEN2_5 = False

try:
    from transformers import Qwen3VLForConditionalGeneration

    HAS_QWEN3 = True
except ImportError:
    Qwen3VLForConditionalGeneration = None
    HAS_QWEN3 = False

try:
    from qwen_vl_utils import process_vision_info

    HAS_QWEN_UTILS = True
except ImportError:
    process_vision_info = None
    HAS_QWEN_UTILS = False

# Add parent dir to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

try:
    from online_utils import (
        ProbeHook,
        extract_layer_from_path,
        load_probe,
        predict_probe_on_activation,
    )
except ImportError:
    from self_correction.online_utils import (
        ProbeHook,
        extract_layer_from_path,
        load_probe,
        predict_probe_on_activation,
    )

from counting_vlm_backend import (
    MODEL_FAMILY_INTERNVL,
    MODEL_FAMILY_QWEN,
    detect_model_family,
    get_model_device,
    load_internvl_model_and_tokenizer,
    run_internvl_chat,
    run_internvl_chat_with_all_activations,
    select_activation_from_hidden_states,
)

SYSTEM_PROMPT = "You are a helpful assistant. Output only the final count in the format {count}."
BASE_QUESTION = "How many object(s) are in this image? Answer:"
INTERVENTION_MESSAGES = {
    # Keep both keys as intentional aliases.
    "strong": "That's definitely wrong. The correct count should be:",
    "stronger": "That's definitely wrong. The correct count should be:",
}
MESSAGE_TYPES = tuple(INTERVENTION_MESSAGES.keys())

WORD_TO_INT = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
}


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


def get_message_content(msg_type):
    return INTERVENTION_MESSAGES[msg_type]


def extract_probe_tag(probe_path):
    probe_file = os.path.basename(os.path.normpath(probe_path))
    match = re.search(r"error_detector_(.+?)_best", probe_file)
    if match:
        return match.group(1)
    return os.path.splitext(probe_file)[0]


def resolve_test_meta_path(dataset_name, model_name, explicit_path=""):
    checked_paths = []

    if explicit_path:
        explicit_candidates = [Path(explicit_path)]
        if not Path(explicit_path).is_absolute():
            explicit_candidates.append(Path(parent_dir) / explicit_path)
            explicit_candidates.append(Path.cwd() / explicit_path)

        for candidate in explicit_candidates:
            checked_paths.append(candidate)
            if candidate.is_file():
                return str(candidate), [str(p) for p in checked_paths]

    default_name = f"testing_samples_{dataset_name}_{model_name}.json"
    default_candidates = [
        Path(parent_dir) / "probing_results" / default_name,
        Path(parent_dir) / "probing_results_10K_epochs" / default_name,
    ]

    for candidate in default_candidates:
        checked_paths.append(candidate)
        if candidate.is_file():
            return str(candidate), [str(p) for p in checked_paths]

    return None, [str(p) for p in checked_paths]


def get_data_dir_candidates(data_dir_arg):
    data_dir = Path(data_dir_arg)
    candidates = []

    if data_dir.is_absolute():
        candidates.append(data_dir)
    else:
        candidates.append(Path.cwd() / data_dir)
        candidates.append(Path(parent_dir) / data_dir)

    deduped = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def resolve_image_path(item, data_dir_candidates):
    sample_id = str(item.get("id", "")).strip()
    raw_path = item.get("image_path")
    candidates = []

    if isinstance(raw_path, str) and raw_path.strip():
        raw_path = raw_path.strip()
        raw_path_obj = Path(raw_path)
        candidates.append(raw_path_obj)

        if not raw_path_obj.is_absolute():
            candidates.append(Path.cwd() / raw_path_obj)
            candidates.append(Path(parent_dir) / raw_path_obj)

        if raw_path.startswith("arithmetic-error-probing/"):
            stripped = raw_path.replace("arithmetic-error-probing/", "", 1)
            candidates.append(Path(parent_dir) / stripped)
            candidates.append(Path.cwd() / stripped)

    if sample_id:
        for data_root in data_dir_candidates:
            candidates.append(data_root / "images" / sample_id)

    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return str(candidate)

    return None


def select_qwen_model_class(model_id):
    if "Qwen3" in model_id:
        if HAS_QWEN3:
            return Qwen3VLForConditionalGeneration
        raise RuntimeError(
            "Qwen3 model requested, but Qwen3VLForConditionalGeneration is unavailable in this "
            "Transformers install."
        )

    if "Qwen2.5" in model_id:
        if HAS_QWEN2_5:
            return Qwen2_5_VLForConditionalGeneration
        print(
            "[WARN] Qwen2.5 model requested, but Qwen2_5_VLForConditionalGeneration is unavailable. "
            "Falling back to AutoModelForCausalLM."
        )
        return AutoModelForCausalLM

    if "Qwen2" in model_id:
        if HAS_QWEN2:
            return Qwen2VLForConditionalGeneration
        print(
            "[WARN] Qwen2 model requested, but Qwen2VLForConditionalGeneration is unavailable. "
            "Falling back to AutoModelForCausalLM."
        )
        return AutoModelForCausalLM

    return AutoModelForCausalLM


def ensure_qwen3_runtime_support(model_id):
    if "Qwen3" not in model_id:
        return True
    if HAS_QWEN3:
        return True

    try:
        import transformers  # local import to keep startup robust

        transformers_version = transformers.__version__
    except Exception:
        transformers_version = "unknown"

    print(
        "[ERROR] Qwen3 model requested, but Qwen3VLForConditionalGeneration is unavailable "
        f"(transformers={transformers_version})."
    )
    print("[ERROR] Install a compatible version and retry:")
    print("  pip install --upgrade \"transformers>=4.57.0\" qwen-vl-utils")
    print("  # or")
    print("  pip install --upgrade git+https://github.com/huggingface/transformers.git")
    return False


def build_qwen_inputs(processor, messages, device):
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,  # disable reasoning tokens for reproducibility
    )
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
    return inputs.to(device)


def generate_qwen_response(model, processor, inputs, max_new_tokens):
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
    return processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


def sanitize_tag(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(value)).strip("-")


def infer_output_dir_from_probe_path(probe_path):
    """Infer online-results directory from probe checkpoint location."""
    probe_path_obj = Path(probe_path).resolve()

    # Preferred: .../probing_results_SEED_<seed>/...
    for parent in probe_path_obj.parents:
        if re.match(r"probing_results_SEED_\d+$", parent.name):
            return str(parent / "online_results")

    # Also support special experiment dirs like probing_results_2K_epochs_seed_42.
    for parent in probe_path_obj.parents:
        if re.match(r"probing_results_.*_seed_\d+$", parent.name):
            return str(parent / "online_results")

    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help=(
            "Optional directory to save online results. "
            "If omitted, inferred from --probe_path (e.g., probing_results_SEED_*/online_results)."
        ),
    )
    parser.add_argument(
        "--results_file",
        type=str,
        default="",
        help=(
            "[Deprecated] Optional output path anchor. "
            "If provided, only its directory is used."
        ),
    )
    parser.add_argument("--test_meta_file", type=str, default="", help="Optional explicit path to testing_samples_*.json.")
    parser.add_argument("--data_dir", type=str, default="data/counting", help="Data directory")
    parser.add_argument(
        "--message_type",
        type=str,
        default="stronger",
        choices=MESSAGE_TYPES,
        help="Intervention message template.",
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2-VL-3B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--probe_path", type=str, required=True, help="Absolute path to the trained probe .pt file")
    parser.add_argument(
        "--layer_indexing",
        type=str,
        default="hidden_state",
        choices=["hidden_state", "module"],
        help="Interpretation of probe layer index in checkpoint filename.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--baseline_source",
        type=str,
        default="regenerate",
        choices=["regenerate", "metadata"],
        help="How to compute baseline output. Default regenerates with the current model for fair comparison.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max tokens for each generation call.")

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"[INFO] Model: {args.model_id}")
    print(f"[INFO] Probe: {args.probe_path}")
    print(f"[INFO] Baseline source: {args.baseline_source}")
    print(f"[INFO] Max new tokens: {args.max_new_tokens}")

    dataset_name = os.path.basename(os.path.normpath(args.data_dir))
    model_name = args.model_id.split("/")[-1]

    test_meta_path, checked_paths = resolve_test_meta_path(
        dataset_name=dataset_name,
        model_name=model_name,
        explicit_path=args.test_meta_file,
    )
    if test_meta_path is None:
        print("[ERROR] Test metadata file not found. Checked paths:")
        for path in checked_paths:
            print(f"  - {path}")
        print("Please ensure you have run the training script which generates this file.")
        return

    print(f"[INFO] Loading test samples from {test_meta_path}...")
    with open(test_meta_path, "r") as f:
        test_samples = json.load(f)

    print(f"[INFO] Found {len(test_samples)} test samples.")

    try:
        model_family = detect_model_family(args.model_id)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return

    print(f"[INFO] Detected model family: {model_family}")

    if model_family == MODEL_FAMILY_QWEN and not ensure_qwen3_runtime_support(args.model_id):
        return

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
            print(f"[ERROR] Unsupported model family: {model_family}")
            return
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    model_device = get_model_device(model)

    hook = None
    probe = None
    layer_idx = None
    try:
        layer_idx = extract_layer_from_path(args.probe_path)
        if layer_idx is None:
            print("[ERROR] Could not extract layer index from probe filename.")
            return

        probe = load_probe(args.probe_path, device=model_device)

        if model_family == MODEL_FAMILY_QWEN:
            hook = ProbeHook(
                model,
                probe,
                layer_idx,
                device=model_device,
                layer_indexing=args.layer_indexing,
            )
            hook.register()
    except Exception as e:
        print(f"[ERROR] Probe setup failed: {e}")
        return

    baseline_correct = 0
    online_correct = 0
    evaluated_total = 0

    probe_decisions = 0
    interventions_triggered = 0
    interventions_applied = 0
    interventions_triggered_on_evaluated = 0
    interventions_applied_on_evaluated = 0
    skipped_missing_image = 0
    input_failures = 0
    generation_failures = 0
    baseline_generation_failures = 0
    online_generation_failures = 0
    hook_misses = 0

    results_detail = []

    warning_msg = get_message_content(args.message_type)
    data_dir_candidates = get_data_dir_candidates(args.data_dir)

    print(f"[INFO] Starting online evaluation on {len(test_samples)} samples...")
    print(f"[INFO] Intervention Message: '{warning_msg}'")

    try:
        for item in tqdm(test_samples, desc="Online correction"):
            sample_id = str(item.get("id", "unknown"))
            true_count = item.get("count")
            metadata_baseline_resp = item.get("model_response", "")
            metadata_baseline_pred = parse_response(metadata_baseline_resp)

            if true_count is None:
                input_failures += 1
                results_detail.append(
                    {
                        "id": sample_id,
                        "status": "error",
                        "error": "Missing 'count' in metadata sample.",
                    }
                )
                continue
            try:
                true_count = int(true_count)
            except (TypeError, ValueError):
                input_failures += 1
                results_detail.append(
                    {
                        "id": sample_id,
                        "status": "error",
                        "error": f"Invalid 'count' value: {true_count!r}",
                    }
                )
                continue

            image_path = resolve_image_path(item, data_dir_candidates)
            if image_path is None:
                skipped_missing_image += 1
                results_detail.append(
                    {
                        "id": sample_id,
                        "status": "skipped_missing_image",
                        "image_path_raw": item.get("image_path"),
                    }
                )
                continue

            intervention_attempted = False
            intervention_applied = False
            intervention_error = None

            if model_family == MODEL_FAMILY_QWEN:
                base_messages = [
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
                ]

                try:
                    hook.reset()
                    base_inputs = build_qwen_inputs(io_obj, base_messages, model_device)
                    with torch.no_grad():
                        _ = model(**base_inputs, output_hidden_states=False)
                except Exception as e:
                    input_failures += 1
                    results_detail.append(
                        {
                            "id": sample_id,
                            "status": "error",
                            "error": f"Input/pre-fill failure: {e}",
                        }
                    )
                    continue

                is_error_predicted, conf = hook.predict()
                probe_decisions += 1
                if is_error_predicted is None:
                    hook_misses += 1
                    is_error_predicted = False
                    conf = 0.0
                else:
                    is_error_predicted = bool(is_error_predicted)
                    conf = float(conf)

                if args.baseline_source == "regenerate":
                    try:
                        baseline_resp = generate_qwen_response(model, io_obj, base_inputs, args.max_new_tokens)
                    except Exception as e:
                        generation_failures += 1
                        baseline_generation_failures += 1
                        results_detail.append(
                            {
                                "id": sample_id,
                                "status": "error",
                                "error": f"Baseline generation failure: {e}",
                                "probe_predicted_error": is_error_predicted,
                                "probe_confidence": conf,
                            }
                        )
                        continue
                    baseline_pred = parse_response(baseline_resp)
                    baseline_source_used = "regenerated"
                else:
                    baseline_resp = metadata_baseline_resp
                    baseline_pred = metadata_baseline_pred
                    baseline_source_used = "metadata"

                is_baseline_correct = baseline_pred == true_count

                if is_error_predicted:
                    interventions_triggered += 1
                    intervention_attempted = True
                    messages_intervened = [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image_path},
                                {"type": "text", "text": f"{BASE_QUESTION} {warning_msg} Count:"},
                            ],
                        },
                    ]
                    try:
                        intervention_inputs = build_qwen_inputs(io_obj, messages_intervened, model_device)
                        output_text = generate_qwen_response(
                            model, io_obj, intervention_inputs, args.max_new_tokens
                        )
                        intervention_applied = True
                        interventions_applied += 1
                    except Exception as e:
                        generation_failures += 1
                        online_generation_failures += 1
                        intervention_error = f"Intervention generation failure: {e}"
                        results_detail.append(
                            {
                                "id": sample_id,
                                "status": "error",
                                "error": intervention_error,
                                "probe_predicted_error": is_error_predicted,
                                "probe_confidence": conf,
                                "intervention_attempted": intervention_attempted,
                                "intervention_applied": intervention_applied,
                                "intervention_error": intervention_error,
                            }
                        )
                        continue
                else:
                    if args.baseline_source == "regenerate":
                        output_text = baseline_resp
                    else:
                        try:
                            output_text = generate_qwen_response(model, io_obj, base_inputs, args.max_new_tokens)
                        except Exception as e:
                            generation_failures += 1
                            online_generation_failures += 1
                            results_detail.append(
                                {
                                    "id": sample_id,
                                    "status": "error",
                                    "error": f"Online generation failure: {e}",
                                    "probe_predicted_error": is_error_predicted,
                                    "probe_confidence": conf,
                                    "intervention_attempted": intervention_attempted,
                                    "intervention_applied": intervention_applied,
                                    "intervention_error": intervention_error,
                                }
                            )
                            continue
            else:
                base_query = f"<image>\n{BASE_QUESTION}"
                try:
                    base_generated_resp, sample_layers = run_internvl_chat_with_all_activations(
                        model=model,
                        tokenizer=io_obj,
                        image_path=image_path,
                        query=base_query,
                        max_new_tokens=args.max_new_tokens,
                    )
                except Exception as e:
                    generation_failures += 1
                    if args.baseline_source == "regenerate":
                        baseline_generation_failures += 1
                    else:
                        online_generation_failures += 1
                    results_detail.append(
                        {
                            "id": sample_id,
                            "status": "error",
                            "error": f"InternVL base generation failure: {e}",
                        }
                    )
                    continue

                activation = select_activation_from_hidden_states(
                    sample_layers,
                    layer_idx,
                    args.layer_indexing,
                )
                is_error_predicted, conf = predict_probe_on_activation(
                    probe,
                    activation,
                    device=model_device,
                )
                probe_decisions += 1
                if is_error_predicted is None:
                    hook_misses += 1
                    is_error_predicted = False
                    conf = 0.0
                else:
                    is_error_predicted = bool(is_error_predicted)
                    conf = float(conf)

                if args.baseline_source == "regenerate":
                    baseline_resp = base_generated_resp
                    baseline_pred = parse_response(baseline_resp)
                    baseline_source_used = "regenerated"
                else:
                    baseline_resp = metadata_baseline_resp
                    baseline_pred = metadata_baseline_pred
                    baseline_source_used = "metadata"

                is_baseline_correct = baseline_pred == true_count

                if is_error_predicted:
                    interventions_triggered += 1
                    intervention_attempted = True
                    intervention_query = f"<image>\n{BASE_QUESTION} {warning_msg} Count:"
                    try:
                        output_text = run_internvl_chat(
                            model=model,
                            tokenizer=io_obj,
                            image_path=image_path,
                            query=intervention_query,
                            max_new_tokens=args.max_new_tokens,
                        )
                        intervention_applied = True
                        interventions_applied += 1
                    except Exception as e:
                        generation_failures += 1
                        online_generation_failures += 1
                        intervention_error = f"Intervention generation failure: {e}"
                        results_detail.append(
                            {
                                "id": sample_id,
                                "status": "error",
                                "error": intervention_error,
                                "probe_predicted_error": is_error_predicted,
                                "probe_confidence": conf,
                                "intervention_attempted": intervention_attempted,
                                "intervention_applied": intervention_applied,
                                "intervention_error": intervention_error,
                            }
                        )
                        continue
                else:
                    output_text = base_generated_resp

            online_pred = parse_response(output_text)
            is_online_correct = online_pred == true_count

            if is_baseline_correct:
                baseline_correct += 1
            if is_online_correct:
                online_correct += 1

            evaluated_total += 1
            if is_error_predicted:
                interventions_triggered_on_evaluated += 1
            if intervention_applied:
                interventions_applied_on_evaluated += 1

            results_detail.append(
                {
                    "id": sample_id,
                    "status": "ok",
                    "true_count": true_count,
                    "image_path": image_path,
                    "baseline_source": baseline_source_used,
                    "baseline_response": baseline_resp,
                    "baseline_pred": baseline_pred,
                    "baseline_correct": is_baseline_correct,
                    "metadata_baseline_pred": metadata_baseline_pred,
                    "probe_predicted_error": is_error_predicted,
                    "probe_confidence": conf,
                    "intervention_attempted": intervention_attempted,
                    "intervention_applied": intervention_applied,
                    "intervention_error": intervention_error,
                    "online_response": output_text,
                    "online_pred": online_pred,
                    "online_correct": is_online_correct,
                }
            )
    finally:
        if hook is not None:
            hook.remove()

    accuracy_before = baseline_correct / evaluated_total if evaluated_total > 0 else 0
    accuracy_after = online_correct / evaluated_total if evaluated_total > 0 else 0
    intervention_trigger_rate = interventions_triggered / probe_decisions if probe_decisions > 0 else 0
    intervention_apply_rate = interventions_applied / probe_decisions if probe_decisions > 0 else 0
    intervention_trigger_rate_on_evaluated = (
        interventions_triggered_on_evaluated / evaluated_total if evaluated_total > 0 else 0
    )
    intervention_apply_rate_on_evaluated = (
        interventions_applied_on_evaluated / evaluated_total if evaluated_total > 0 else 0
    )

    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print(f"Metadata Samples:  {len(test_samples)}")
    print(f"Evaluated Samples: {evaluated_total}")
    print(f"Baseline Accuracy: {accuracy_before:.2%} ({baseline_correct}/{evaluated_total})")
    print(f"Online Accuracy:   {accuracy_after:.2%} ({online_correct}/{evaluated_total})")
    print(f"Improvement:       {accuracy_after - accuracy_before:+.2%}")
    print(
        f"Intervention Trigger Rate (all decisions): "
        f"{intervention_trigger_rate:.2%} ({interventions_triggered}/{probe_decisions})"
    )
    print(
        f"Intervention Apply Rate (all decisions):   "
        f"{intervention_apply_rate:.2%} ({interventions_applied}/{probe_decisions})"
    )
    print(
        f"Intervention Trigger Rate (evaluated):     "
        f"{intervention_trigger_rate_on_evaluated:.2%} "
        f"({interventions_triggered_on_evaluated}/{evaluated_total})"
    )
    print(
        f"Intervention Apply Rate (evaluated):       "
        f"{intervention_apply_rate_on_evaluated:.2%} "
        f"({interventions_applied_on_evaluated}/{evaluated_total})"
    )
    print(f"Skipped Images:    {skipped_missing_image}")
    print(f"Input Failures:    {input_failures}")
    print(f"Generation Errors: {generation_failures}")
    print(f"  - Baseline generation errors: {baseline_generation_failures}")
    print(f"  - Online generation errors:   {online_generation_failures}")
    print(f"Hook Misses:       {hook_misses}")
    print("=" * 50)

    probe_tag = extract_probe_tag(args.probe_path)
    results_filename = (
        f"{sanitize_tag(dataset_name)}_{sanitize_tag(model_name)}_with_{sanitize_tag(probe_tag)}"
        f"__msg_{sanitize_tag(args.message_type)}"
        f"__seed_{args.seed}"
        f"__idx_{sanitize_tag(args.layer_indexing)}"
        f"__baseline_{sanitize_tag(args.baseline_source)}.json"
    )

    # Resolve output directory by priority:
    # 1) explicit --output_dir
    # 2) legacy --results_file directory (deprecated)
    # 3) infer from probe path
    # 4) fallback to <repo>/probing_results/online_results
    output_dir = args.output_dir.strip()

    if not output_dir and args.results_file:
        output_dir = os.path.dirname(args.results_file)
        if output_dir:
            print("[WARN] --results_file is deprecated. Use --output_dir instead.")

    if not output_dir:
        output_dir = infer_output_dir_from_probe_path(args.probe_path)

    if not output_dir:
        output_dir = os.path.join(parent_dir, "probing_results", "online_results")

    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, results_filename)
    print(f"[INFO] Output directory: {output_dir}")

    with open(results_path, "w") as f:
        json.dump(
            {
                "summary": {
                    "accuracy_before": accuracy_before,
                    "accuracy_after": accuracy_after,
                    "dataset": dataset_name,
                    "model": args.model_id,
                    "model_family": model_family,
                    "probe": args.probe_path,
                    "message_type": args.message_type,
                    "message": warning_msg,
                    "layer_indexing": args.layer_indexing,
                    "baseline_source": args.baseline_source,
                    "max_new_tokens": args.max_new_tokens,
                    "metadata_file": test_meta_path,
                    "metadata_samples": len(test_samples),
                    "evaluated_samples": evaluated_total,
                    "probe_decisions": probe_decisions,
                    "interventions_triggered": interventions_triggered,
                    "interventions_applied": interventions_applied,
                    "interventions_triggered_on_evaluated": interventions_triggered_on_evaluated,
                    "interventions_applied_on_evaluated": interventions_applied_on_evaluated,
                    "intervention_trigger_rate": intervention_trigger_rate,
                    "intervention_apply_rate": intervention_apply_rate,
                    "intervention_trigger_rate_on_evaluated": intervention_trigger_rate_on_evaluated,
                    "intervention_apply_rate_on_evaluated": intervention_apply_rate_on_evaluated,
                    "skipped_missing_image": skipped_missing_image,
                    "input_failures": input_failures,
                    "generation_failures": generation_failures,
                    "baseline_generation_failures": baseline_generation_failures,
                    "online_generation_failures": online_generation_failures,
                    "hook_misses": hook_misses,
                },
                "details": results_detail,
            },
            f,
            indent=2,
        )

    print(f"[INFO] Detailed results saved to {results_path}")


if __name__ == "__main__":
    main()
