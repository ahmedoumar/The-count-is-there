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


def _from_pretrained_with_dtype(auto_model_cls, model_id, dtype, **kwargs):
    try:
        return auto_model_cls.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError as exc:
        # transformers<5 used torch_dtype instead of dtype.
        if "dtype" not in str(exc):
            raise
        return auto_model_cls.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


def _load_internvl_with_compatible_kwargs(auto_model_cls, model_id, dtype, load_kwargs):
    kwargs = {k: v for k, v in load_kwargs.items() if v is not None}
    try:
        return _from_pretrained_with_dtype(auto_model_cls, model_id, dtype, **kwargs)
    except TypeError as exc:
        # Some InternVL remote-code revisions may not accept these optional args.
        msg = str(exc)
        fallback_kwargs = dict(kwargs)
        removed_any = False
        for key in ("attn_implementation", "use_flash_attn"):
            if key in fallback_kwargs and f"'{key}'" in msg:
                fallback_kwargs.pop(key)
                removed_any = True
        if not removed_any:
            raise
        return _from_pretrained_with_dtype(auto_model_cls, model_id, dtype, **fallback_kwargs)


def _is_retryable_internvl_error(exc):
    message = str(exc).lower()
    return "meta tensor" in message or "all_tied_weights_keys" in message


import contextlib


@contextlib.contextmanager
def _patch_tensor_item_for_meta():
    """Temporarily monkey-patch torch.Tensor.item so that meta tensors
    return a scalar 0 instead of raising.  InternVL2-4B's remote code
    calls .item() during model __init__ which crashes when
    low_cpu_mem_usage=True or device_map='auto' creates meta tensors."""
    _original_item = torch.Tensor.item

    def _safe_item(self):
        if self.is_meta:
            return 0
        return _original_item(self)

    torch.Tensor.item = _safe_item
    try:
        yield
    finally:
        torch.Tensor.item = _original_item


@contextlib.contextmanager
def _patch_tied_weights_keys():
    """Ensure InternVL model instances have ``all_tied_weights_keys``.

    transformers >= 5.0 accesses ``self.all_tied_weights_keys`` (a dict)
    during ``from_pretrained``.  InternVL2-4B's remote ``InternVLChatModel``
    overrides ``__init__`` without calling the newer ``PreTrainedModel.__init__``
    that initialises this attribute, causing an ``AttributeError``.

    We monkey-patch ``PreTrainedModel.__init__`` so that every new instance
    gets ``all_tied_weights_keys = {}`` if the original init didn't set it.
    """
    try:
        from transformers import PreTrainedModel
    except ImportError:
        yield
        return

    _original_init = PreTrainedModel.__init__

    def _patched_init(self, *args, **kwargs):
        _original_init(self, *args, **kwargs)
        if not hasattr(self, "all_tied_weights_keys"):
            self.all_tied_weights_keys = {}

    PreTrainedModel.__init__ = _patched_init
    try:
        yield
    finally:
        PreTrainedModel.__init__ = _original_init


def _ensure_dynamic_cache_seen_tokens():
    """Add compatibility shims to ``DynamicCache`` for deprecated attributes.

    transformers >= 5.0 removed several ``DynamicCache`` attributes that
    InternVL2-4B's remote Phi3 code still references:
    - ``seen_tokens``  → replaced by ``get_seq_length()``
    - ``get_usable_length(new_seq_len, layer_idx)`` → removed
    - ``get_max_length()`` → removed

    We add permanent shims so the old remote code keeps working.
    """
    try:
        from transformers import DynamicCache
    except ImportError:
        return

    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

    if not hasattr(DynamicCache, "get_usable_length"):
        def _get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
            return self.get_seq_length(layer_idx)
        DynamicCache.get_usable_length = _get_usable_length

    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: None


def _patch_internvl_phi3_for_transformers5(model):
    """Patch InternVL2-4B's Phi3 language model for transformers >= 5.x.

    transformers 5.x's ``generate()`` no longer calls ``prepare_inputs_for_generation``
    from remote code.  Instead it uses ``_cache_dependant_input_preparation`` which may
    pass ``input_ids`` with ``shape=(batch, 0)`` during cached generation steps.
    The old Phi3 ``forward()`` method breaks because ``seq_length=0`` causes
    ``position_ids.view(-1, 0)`` to fail with mismatching sizes.

    This function:
    1. Deletes the old ``prepare_inputs_for_generation`` (dead code in transformers 5.x).
    2. Wraps ``Phi3ForCausalLM.forward`` to fix zero-length ``input_ids``.
    """
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return

    cls_name = type(language_model).__name__
    if "Phi3" not in cls_name:
        return

    # 1) Remove old prepare_inputs_for_generation so GenerationMixin's default is used
    lm_cls = type(language_model)
    if "prepare_inputs_for_generation" in lm_cls.__dict__:
        delattr(lm_cls, "prepare_inputs_for_generation")

    # 2) Wrap the CausalLM forward to fix zero-length input_ids
    _original_causal_forward = lm_cls.forward

    import functools

    @functools.wraps(_original_causal_forward)
    def _patched_causal_forward(self, input_ids=None, attention_mask=None,
                                position_ids=None, past_key_values=None,
                                inputs_embeds=None, labels=None, use_cache=None,
                                output_attentions=None, output_hidden_states=None,
                                return_dict=None, **kwargs):
        # Extract cache_position (used by transformers 5.x) but don't pass it
        # to the old Phi3 forward which doesn't accept it.
        cache_position = kwargs.pop("cache_position", None)

        # transformers 5.x may pass input_ids with shape (batch, 0) during cached gen
        if input_ids is not None and input_ids.numel() == 0 and inputs_embeds is None:
            if cache_position is not None:
                batch_size = input_ids.shape[0]
                device = input_ids.device
                # Create a dummy single-token input; the KV cache has the real context.
                # The token value doesn't matter much since cached KV states dominate.
                input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                if position_ids is not None and position_ids.numel() > 0:
                    pass  # keep transformers 5.x position_ids
                else:
                    position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        return _original_causal_forward(
            self, input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    lm_cls.forward = _patched_causal_forward

    # 3) Patch the inner Phi3Model.forward to tolerate seq_length=0
    inner_model = getattr(language_model, "model", None)
    if inner_model is None:
        return

    inner_cls = type(inner_model)
    _original_inner_forward = inner_cls.forward

    @functools.wraps(_original_inner_forward)
    def _patched_inner_forward(self, input_ids=None, attention_mask=None,
                               position_ids=None, past_key_values=None,
                               inputs_embeds=None, use_cache=None,
                               output_attentions=None, output_hidden_states=None,
                               return_dict=None, **kwargs):
        # Strip cache_position — the old Phi3Model.forward doesn't accept it
        cache_position = kwargs.pop("cache_position", None)

        # Fix: when input_ids has shape (batch, 0), create a minimal 1-token input
        if input_ids is not None and input_ids.shape[-1] == 0:
            if past_key_values is not None:
                batch_size = input_ids.shape[0]
                device = input_ids.device
                input_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                if position_ids is not None and position_ids.numel() > 0:
                    pass
                elif cache_position is not None:
                    position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)

        return _original_inner_forward(
            self, input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, use_cache=use_cache,
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    inner_cls.forward = _patched_inner_forward


def load_internvl_model_and_tokenizer(model_id):
    from transformers import AutoModel, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if has_cuda else torch.float32

    # InternVL2-4B's remote code needed a GenerationMixin fix for transformers>=4.52.
    # Use fixed revision by default, while allowing override via env var.
    revision = None
    if "OpenGVLab/InternVL2-4B" in model_id:
        revision = os.environ.get("INTERNVL2_4B_REVISION", INTERNVL2_4B_GENERATE_FIX_REVISION)

    base_load_kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "device_map": "auto" if has_cuda else None,
        "revision": revision,
        # Avoid flash-attention window-size incompatibilities for InternVL.
        "attn_implementation": "eager",
        "use_flash_attn": False,
    }

    load_attempts = [base_load_kwargs]
    load_attempts.append({**base_load_kwargs, "low_cpu_mem_usage": False})
    if has_cuda:
        load_attempts.append(
            {
                **base_load_kwargs,
                "low_cpu_mem_usage": False,
                "device_map": None,
            }
        )

    model = None
    last_exc = None
    for attempt_idx, attempt_kwargs in enumerate(load_attempts):
        try:
            if attempt_idx > 0:
                print(
                    "Retrying InternVL load with conservative settings "
                    f"(attempt {attempt_idx + 1}/{len(load_attempts)})."
                )
            with _patch_tensor_item_for_meta(), _patch_tied_weights_keys():
                model = _load_internvl_with_compatible_kwargs(
                    AutoModel,
                    model_id,
                    dtype,
                    attempt_kwargs,
                )
            break
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_internvl_error(exc):
                raise

    if model is None:
        raise last_exc

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        use_fast=False,
        revision=revision,
    )
    ensure_language_model_generate(model)
    _ensure_dynamic_cache_seen_tokens()
    _patch_internvl_phi3_for_transformers5(model)

    # Suppress noisy logging error from transformers' AttentionMaskConverter
    # deprecation warning (bug: logger.warning_once(msg, FutureWarning) with bad formatting).
    import logging
    logging.getLogger("transformers.modeling_attn_mask_utils").setLevel(logging.ERROR)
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
