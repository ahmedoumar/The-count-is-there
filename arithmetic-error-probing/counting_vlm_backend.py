import os
from pathlib import Path

import torch
from PIL import Image

MODEL_FAMILY_QWEN = "qwen"
MODEL_FAMILY_INTERNVL = "internvl"
INTERNVL2_4B_GENERATE_FIX_REVISION = "528e400bbff89b08b9b0032137b6a9ca59dcfa09"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def detect_model_family(model_id):
    lowered = str(model_id).lower()
    if "internvl" in lowered:
        return MODEL_FAMILY_INTERNVL
    if "qwen" in lowered:
        return MODEL_FAMILY_QWEN
    raise ValueError(
        f"Unsupported model_id '{model_id}'. Supported families: Qwen and InternVL."
    )


def normalize_model_tag(model_name_or_id):
    if not isinstance(model_name_or_id, str):
        return str(model_name_or_id)
    value = model_name_or_id.strip()
    if not value:
        return value
    if "/" in value:
        value = value.split("/")[-1]
    return value


def get_model_device(model):
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_counting_image_path(item, data_dir):
    sample_id = str(item.get("id", "")).strip()
    raw_path = item.get("image_path", "")
    candidates = []

    if isinstance(raw_path, str) and raw_path.strip():
        raw_path = raw_path.strip()
        raw_obj = Path(raw_path)
        candidates.append(raw_obj)
        if not raw_obj.is_absolute():
            candidates.append(Path.cwd() / raw_obj)
            candidates.append((Path.cwd() / ".." / raw_obj).resolve())
        if raw_path.startswith("arithmetic-error-probing/"):
            stripped = raw_path.replace("arithmetic-error-probing/", "", 1)
            candidates.append(Path.cwd() / stripped)
            candidates.append((Path.cwd() / ".." / stripped).resolve())

    if sample_id:
        data_root = Path(data_dir)
        if data_root.is_absolute():
            candidates.append(data_root / "images" / sample_id)
        else:
            candidates.append(Path.cwd() / data_root / "images" / sample_id)
            candidates.append((Path.cwd() / ".." / data_root / "images" / sample_id).resolve())

    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def _build_internvl_transform(input_size):
    try:
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
    except ImportError as exc:
        raise ImportError(
            "InternVL image preprocessing requires torchvision. "
            "Please install torchvision in the current environment."
        ) from exc

    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for idx in range(blocks):
        box = (
            (idx % (target_width // image_size)) * image_size,
            (idx // (target_width // image_size)) * image_size,
            ((idx % (target_width // image_size)) + 1) * image_size,
            ((idx // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    assert len(processed_images) == blocks

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def build_internvl_pixel_values(image_path, input_size=448, max_num=12, device=None, dtype=None):
    image = Image.open(image_path).convert("RGB")
    transform = _build_internvl_transform(input_size=input_size)
    images = _dynamic_preprocess(
        image,
        image_size=input_size,
        use_thumbnail=True,
        max_num=max_num,
    )
    pixel_values = torch.stack([transform(tile) for tile in images])
    if dtype is not None:
        pixel_values = pixel_values.to(dtype=dtype)
    if device is not None:
        pixel_values = pixel_values.to(device)
    return pixel_values


def load_internvl_model_and_tokenizer(model_id):
    from transformers import AutoModel, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if has_cuda else torch.float32

    # InternVL2-4B's remote code needed a GenerationMixin fix for transformers>=4.52.
    # Use fixed revision by default, while allowing override via env var.
    revision = None
    if "OpenGVLab/InternVL2-4B" in model_id:
        revision = os.environ.get("INTERNVL2_4B_REVISION", INTERNVL2_4B_GENERATE_FIX_REVISION)

    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto" if has_cuda else None,
        revision=revision,
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        use_fast=False,
        revision=revision,
    )
    ensure_language_model_generate(model)
    return model, tokenizer


def ensure_language_model_generate(model):
    """
    Compatibility shim for transformers>=4.50 where remote-code classes that
    don't inherit GenerationMixin lose `.generate()`.
    """
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return
    if hasattr(language_model, "generate"):
        return

    try:
        from transformers.generation import GenerationMixin
    except Exception:
        return

    patched_cls = type(
        f"{language_model.__class__.__name__}WithGenerationMixin",
        (language_model.__class__, GenerationMixin),
        {},
    )
    language_model.__class__ = patched_cls


def _extract_hidden_tensor(output):
    hidden = output[0] if isinstance(output, tuple) else output
    if hidden is None:
        return None
    if not isinstance(hidden, torch.Tensor):
        return None
    if hidden.dim() == 2:
        hidden = hidden.unsqueeze(0)
    if hidden.dim() < 3:
        return None
    return hidden


def resolve_transformer_layers(model):
    candidates = [
        "model.layers",
        "model.model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "transformer.h",
        "transformer.layers",
        "layers",
    ]
    for candidate in candidates:
        obj = model
        found = True
        for part in candidate.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                found = False
                break
        if found and isinstance(obj, (torch.nn.ModuleList, list, tuple)):
            return obj

    for _, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            return module
    return None


def resolve_embedding_module(model):
    candidates = [
        "model.embed_tokens",
        "model.model.embed_tokens",
        "language_model.model.embed_tokens",
        "language_model.embed_tokens",
        "embed_tokens",
    ]
    for candidate in candidates:
        obj = model
        found = True
        for part in candidate.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                found = False
                break
        if found and isinstance(obj, torch.nn.Module):
            return obj
    for name, module in model.named_modules():
        if name.endswith("embed_tokens"):
            return module
    return None


def run_internvl_chat(model, tokenizer, image_path, query, max_new_tokens=128):
    model_device = get_model_device(model)
    pixel_dtype = torch.bfloat16 if model_device.type == "cuda" else torch.float32
    pixel_values = build_internvl_pixel_values(
        image_path=image_path,
        device=model_device,
        dtype=pixel_dtype,
    )
    generation_config = {"max_new_tokens": max_new_tokens, "do_sample": False}
    output = model.chat(tokenizer, pixel_values, query, generation_config)
    if isinstance(output, tuple):
        return output[0]
    return output


def run_internvl_chat_with_all_activations(model, tokenizer, image_path, query, max_new_tokens=128):
    layers = resolve_transformer_layers(model)
    if layers is None:
        raise ValueError("Unable to find transformer layers in InternVL model.")

    embedding = resolve_embedding_module(model)
    layer_cache = [None] * len(layers)
    emb_cache = {"value": None}
    handles = []

    def emb_hook(_module, _inputs, output):
        hidden = _extract_hidden_tensor(output)
        if hidden is None or hidden.size(1) <= 1:
            return
        emb_cache["value"] = hidden[:, -1, :].detach().cpu()

    def make_layer_hook(idx):
        def hook_fn(_module, _inputs, output):
            hidden = _extract_hidden_tensor(output)
            if hidden is None or hidden.size(1) <= 1:
                return
            layer_cache[idx] = hidden[:, -1, :].detach().cpu()

        return hook_fn

    if embedding is not None:
        handles.append(embedding.register_forward_hook(emb_hook))
    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_layer_hook(idx)))

    try:
        response = run_internvl_chat(
            model=model,
            tokenizer=tokenizer,
            image_path=image_path,
            query=query,
            max_new_tokens=max_new_tokens,
        )
    finally:
        for handle in handles:
            handle.remove()

    sample_layers = []
    if emb_cache["value"] is not None:
        sample_layers.append(emb_cache["value"][0].view(1, 1, -1).clone())
    else:
        # Keep hidden-state indexing aligned with Qwen (index 0 = embedding output)
        first_layer = next((entry for entry in layer_cache if entry is not None), None)
        if first_layer is not None:
            sample_layers.append(torch.zeros_like(first_layer[0]).view(1, 1, -1))

    for entry in layer_cache:
        if entry is None:
            return response, None
        sample_layers.append(entry[0].view(1, 1, -1).clone())

    if not sample_layers:
        return response, None
    return response, tuple(sample_layers)


def select_activation_from_hidden_states(sample_layers, layer_idx, layer_indexing):
    if sample_layers is None:
        return None
    if layer_indexing == "hidden_state":
        target_idx = layer_idx
    elif layer_indexing == "module":
        target_idx = layer_idx + 1
    else:
        raise ValueError(
            f"Unknown layer_indexing='{layer_indexing}'. Expected 'hidden_state' or 'module'."
        )

    if target_idx < 0 or target_idx >= len(sample_layers):
        return None

    activation = sample_layers[target_idx]
    if not isinstance(activation, torch.Tensor):
        return None
    if activation.dim() == 3:
        return activation.squeeze(1)
    if activation.dim() == 2:
        return activation
    if activation.dim() == 1:
        return activation.unsqueeze(0)
    return None
