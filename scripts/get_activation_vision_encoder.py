import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor


backend_path = "/workspace/vlm-counting-error-probing/arithmetic-error-probing/"
if backend_path not in os.sys.path:
    os.sys.path.append(backend_path)

from counting_vlm_backend import (
    MODEL_FAMILY_INTERNVL,
    MODEL_FAMILY_QWEN,
    build_internvl_pixel_values,
    detect_model_family,
    get_model_device,
    load_internvl_model_and_tokenizer,
    normalize_model_tag,
    resolve_counting_image_path,
    run_internvl_chat,
)


SYSTEM_PROMPT = "You are a helpful assistant. Output only the final count in the format {count}."
USER_PROMPT = "How many object(s) are in this image? Answer:"
INTERNVL_QUERY = (
    "<image>\n"
    "How many object(s) are in this image? "
    "Output only the final count in the format {count}."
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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_qwen_messages(image_path):
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]



def select_qwen_model_class(model_id: str):
    is_qwen3 = "Qwen3" in model_id
    is_qwen2_5 = "Qwen2.5" in model_id
    is_qwen2 = "Qwen2" in model_id and not is_qwen2_5

    if is_qwen3:
        if HAS_QWEN3:
            print("Detected Qwen3 model, using Qwen3VLForConditionalGeneration")
            return Qwen3VLForConditionalGeneration
        print(
            "Detected Qwen3 model but Qwen3VLForConditionalGeneration is unavailable, "
            "falling back to AutoModelForCausalLM"
        )
        return AutoModelForCausalLM

    if is_qwen2_5:
        if HAS_QWEN2_5:
            print("Detected Qwen2.5 model, using Qwen2_5_VLForConditionalGeneration")
            return Qwen2_5_VLForConditionalGeneration
        print(
            "Detected Qwen2.5 model but Qwen2_5_VLForConditionalGeneration is unavailable, "
            "falling back to AutoModelForCausalLM"
        )
        return AutoModelForCausalLM

    if is_qwen2:
        if HAS_QWEN2:
            print("Detected Qwen2 model, using Qwen2VLForConditionalGeneration")
            return Qwen2VLForConditionalGeneration
        print(
            "Detected Qwen2 model but Qwen2VLForConditionalGeneration is unavailable, "
            "falling back to AutoModelForCausalLM"
        )
        return AutoModelForCausalLM

    print("Detected generic Qwen model id, using AutoModelForCausalLM")
    return AutoModelForCausalLM


def load_qwen_model_and_processor(model_id: str):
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
    processor.image_processor.size = {"shortest_edge": 512, "longest_edge": 512}
    processor.image_processor.min_pixels = 16 * 16 * 16    # min 16 patches
    processor.image_processor.max_pixels = 32 * 16 * 16   # max 32 patches
    
    return model, processor



def collect_qwen_vision_activations(model, processor, metadata, data_dir, batch_size, patch_aggregation="mean"):
    id_to_hidden = {}
    model_device = get_model_device(model)
    is_qwen3 = "Qwen3" in str(model.__class__.__name__)

    print(f"Processing Qwen samples in batches of {batch_size} (patch_aggregation={patch_aggregation})...")
    for i in tqdm(range(0, len(metadata), batch_size)):
        batch_items = metadata[i : i + batch_size]

        valid_items = []
        batch_messages = []
        for item in batch_items:
            image_path = resolve_counting_image_path(item, data_dir)
            if image_path is None:
                print(f"[WARN] Could not resolve image path for sample {item.get('id')}. Skipping.")
                continue
            messages = build_qwen_messages(image_path)
            valid_items.append(item)
            batch_messages.append(messages)

        if not valid_items:
            continue

        try:
            
            inputs = processor.apply_chat_template(
                    batch_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                    enable_thinking=False,  # disable reasoning tokens for reproducibility
                )

            inputs = inputs.to(model_device)
            vision_encoder = model.model.visual 
            residual_blocks = vision_encoder.blocks
            
            acts = [None] * len(residual_blocks) # (total_patches_flat, hidden_dim)
            handles = []
            
            def hook_fn(i):
                def _hook(module, inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    acts[i] = x.detach().cpu()
                return _hook
            
            for i, blk in enumerate(residual_blocks):
                handles.append(blk.register_forward_hook(hook_fn(i)))

            with torch.no_grad():
                _ = model.visual(
                    inputs["pixel_values"],
                    grid_thw=inputs.get("image_grid_thw", None),
                    output_hidden_states=True,
                    return_dict=True,  
                ) # returns tuple of (2,3,16,2048)
            
            for h in handles:
                h.remove()
            
            grid = inputs["image_grid_thw"]                     # (B,3) = (T,H,W)
            counts = (grid[:,0] * grid[:,1] * grid[:,2]).tolist()

            offset = 0
            start_indices = []
            last_indices = []
            for c in counts:
                start_indices.append(offset)
                last_indices.append(offset + c - 1)
                offset += c

            for b_idx, item in enumerate(valid_items):
                start_idx = start_indices[b_idx]
                last_idx = last_indices[b_idx]
                if patch_aggregation == "last":
                    sample_layers = tuple(
                        acts[layer_idx][last_idx, :].float().numpy()
                        for layer_idx in range(len(residual_blocks))
                    )
                else:  # "mean"
                    sample_layers = tuple(
                        acts[layer_idx][start_idx:last_idx+1, :].mean(0).float().numpy()
                        for layer_idx in range(len(residual_blocks))
                    )
                id_to_hidden[item["id"]] = sample_layers
                    
                
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    num_beams=1,  # greedy decoding
                )
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            decoded = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            for item, text in zip(valid_items, decoded):
                item["model_response"] = text    
                
            # cleanup
            del inputs
            del generated_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[WARN] Failed batch starting at index {i}: {exc}")  
            continue

    return id_to_hidden


def collect_internvl_vision_activations(model, tokenizer, metadata, data_dir, patch_aggregation="mean"):
    id_to_hidden = {}
    model_device = get_model_device(model)
    pixel_dtype = torch.bfloat16 if model_device.type == "cuda" else torch.float32

    # InternVL vision encoder: model.vision_model.encoder.layers
    vision_model = model.vision_model
    residual_blocks = vision_model.encoder.layers

    print(f"Processing InternVL samples (sample-by-sample, patch_aggregation={patch_aggregation})...")
    for item in tqdm(metadata):
        image_path = resolve_counting_image_path(item, data_dir)
        if image_path is None:
            print(f"[WARN] Could not resolve image path for sample {item.get('id')}. Skipping.")
            continue

        try:
            pixel_values = build_internvl_pixel_values(
                image_path=image_path,
                device=model_device,
                dtype=pixel_dtype,
            )  # (num_tiles+1, 3, 448, 448) — tiles + thumbnail

            acts = [None] * len(residual_blocks)
            handles = []

            def hook_fn(i):
                def _hook(module, inp, out):
                    x = out[0] if isinstance(out, tuple) else out
                    acts[i] = x.detach().cpu()  # (num_tiles+1, tokens_per_tile, hidden_dim)
                return _hook

            for i, blk in enumerate(residual_blocks):
                handles.append(blk.register_forward_hook(hook_fn(i)))

            with torch.no_grad():
                _ = vision_model(pixel_values=pixel_values)

            for h in handles:
                h.remove()

            # Last tile is the thumbnail; aggregate its tokens per the chosen strategy
            if patch_aggregation == "last":
                # Take only the last token position of the last tile
                sample_layers = tuple(
                    acts[layer_idx][-1, -1, :].float().numpy()
                    for layer_idx in range(len(residual_blocks))
                )
            else:  # "mean"
                # Mean-pool all tokens of the last tile
                sample_layers = tuple(
                    acts[layer_idx][-1, :, :].mean(0).float().numpy()
                    for layer_idx in range(len(residual_blocks))
                )
            id_to_hidden[item["id"]] = sample_layers

            # Get model response
            with torch.no_grad():
                response = run_internvl_chat(
                    model=model,
                    tokenizer=tokenizer,
                    image_path=image_path,
                    query=INTERNVL_QUERY,
                )
            item["model_response"] = response

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as exc:
            print(f"[WARN] Failed sample {item.get('id')}: {exc}")
            continue

    return id_to_hidden


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="HuggingFace model ID",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/sing_col_sing_shape",
        help="Path to data directory",
    )
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--patch_aggregation",
        type=str,
        default="mean",
        choices=["mean", "last"],
        help=(
            "How to aggregate image patches into a single vector per layer. "
            "For Qwen: operates over all patches of the image. "
            "For InternVL: operates over tokens of the last tile (thumbnail). "
            "'mean' averages all tokens (default). "
            "'last' takes only the last token position."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="generate_response_and_activation",
        help="Directory to save activations",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    metadata_path = os.path.join(args.data_dir, "metadata.jsonl")
    if not os.path.exists(metadata_path):
        print(f"Error: {metadata_path} not found.")
        return

    with open(metadata_path, "r") as f:
        metadata = [json.loads(line) for line in f]

    print(f"Loaded {len(metadata)} samples.")

    try:
        model_family = detect_model_family(args.model_id)
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    print(f"Detected model family: {model_family}")
    print(f"Loading model: {args.model_id}")

    try:
        if model_family == MODEL_FAMILY_QWEN:
            model, processor = load_qwen_model_and_processor(args.model_id)
            id_to_hidden = collect_qwen_vision_activations(
                model=model,
                processor=processor,
                metadata=metadata,
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                patch_aggregation=args.patch_aggregation,
            )
        else:  # MODEL_FAMILY_INTERNVL
            model, tokenizer = load_internvl_model_and_tokenizer(args.model_id)
            id_to_hidden = collect_internvl_vision_activations(
                model=model,
                tokenizer=tokenizer,
                metadata=metadata,
                data_dir=args.data_dir,
                patch_aggregation=args.patch_aggregation,
            )
    except Exception as exc:
        print(f"Failed to load or run model: {exc}")
        return

    model_tag = normalize_model_tag(args.model_id)
    dataset_name_slug = os.path.basename(os.path.normpath(args.data_dir))

    output_path = os.path.join(args.output_dir, f"{model_tag}_{dataset_name_slug}_{args.patch_aggregation}_hidden_states.pt")
    torch.save(id_to_hidden, output_path)
    print(f"Saved VISION hidden states ({len(id_to_hidden)} samples) to {output_path}")

    ## save model responses in metadata as well for convenience
    response_path = os.path.join(args.output_dir, f"{model_tag}_{dataset_name_slug}_{args.patch_aggregation}_responses.json")
    with open(response_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved responses to {response_path}")

if __name__ == "__main__":
    main()

