import torch
import os
import sys
import re
import json

# Add parent directory to path to import model.py
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

try:
    from model import (
        CircularProbe, CircularErrorDetector, 
        RidgeRegression, RidgeRegressionErrorDetector,
        MLP, MultiClassLogisticRegression
    )
except ImportError as e:
    print(f"[ERROR] Could not import probe classes from model.py: {e}")
    # Fallback/Mock for testing if needed, or raise Error
    raise e

def extract_layer_from_path(probe_path):
    """
    Extracts the layer index from the probe filename.
    Expected format: ..._best_layer_{idx}.pt
    """
    match = re.search(r"best_layer_(\d+)\.pt", probe_path)
    if match:
        return int(match.group(1))
    return None

def load_probe(probe_path, device="cuda"):
    """
    Loads a trained probe from the specified path.
    """
    if not os.path.exists(probe_path):
        raise FileNotFoundError(f"Probe file not found: {probe_path}")
    
    print(f"[INFO] Loading probe from {probe_path}...")
    try:
        # The probes are saved as full objects (torch.save(model)), not state_dicts
        # PyTorch 2.6+ defaults strict loading, so we must enable pickle loading for custom classes
        probe = torch.load(probe_path, map_location=device, weights_only=False)
        
        # "Separately" trained probes are saved as tuples of two models
        if isinstance(probe, (tuple, list)):
            probe = tuple(p.eval().to(device) for p in probe)
        else:
            probe.eval()
            probe.to(device)
        return probe
    except Exception as e:
        print(f"[ERROR] Failed to load probe: {e}")
        raise e


def _predict_with_probe(probe, act):
    """
    Shared probe inference logic.
    Returns (is_error: bool, confidence: float)
    """
    if isinstance(probe, MLP):
        logits = probe(act)

        # Current error-detector MLP is trained with BCEWithLogitsLoss and output_dim=1.
        # Keep support for legacy 2-logit checkpoints as a fallback.
        if logits.dim() == 2 and logits.size(-1) == 1:
            prob_correct = torch.sigmoid(logits).view(-1)[0].item()
            is_error = prob_correct < 0.5
            confidence = prob_correct if not is_error else (1.0 - prob_correct)
        else:
            probs = torch.softmax(logits, dim=-1)
            pred_class = torch.argmax(probs, dim=-1).item()
            # Legacy convention: class 0 = error, class 1 = correct
            is_error = pred_class == 0
            confidence = probs[0, pred_class].item()
        return bool(is_error), float(confidence)

    if isinstance(probe, CircularErrorDetector):
        # Circular Jointly: forward() returns raw logit, apply sigmoid to get probability
        logit = probe(act)
        prob_correct = torch.sigmoid(logit).item()
        is_error = prob_correct < 0.5
        confidence = prob_correct if not is_error else (1.0 - prob_correct)
        return bool(is_error), float(confidence)

    if isinstance(probe, (tuple, list)) and len(probe) == 2:
        # Separated probes (MLP/Circular/Logistic)
        p1, p2 = probe
        if isinstance(p1, MultiClassLogisticRegression) or isinstance(p1, MLP):
            out1 = torch.argmax(p1(act), dim=-1)
            out2 = torch.argmax(p2(act), dim=-1)
            is_error = (out1 != out2).item()
            return bool(is_error), 1.0
        if isinstance(p1, CircularProbe):
            out1 = torch.round(p1.forward_digit(act)) % 10
            out2 = torch.round(p2.forward_digit(act)) % 10
            is_error = (out1 != out2).item()
            return bool(is_error), 1.0
        print("[WARN] Unknown separated probe type")
        return False, 0.0

    print(f"[WARN] Unsupported probe type: {type(probe)}")
    return False, 0.0


def predict_probe_on_activation(probe, activation, device="cuda"):
    """
    Run a loaded probe on an explicit activation tensor.
    activation can be [hidden], [1, hidden], or [1, 1, hidden].
    """
    if activation is None:
        return None, 0.0

    with torch.no_grad():
        act = activation.to(device).float()
        if act.dim() == 1:
            act = act.unsqueeze(0)
        elif act.dim() == 3:
            act = act.squeeze(1)
        if act.dim() != 2:
            print(f"[WARN] Unexpected activation shape: {tuple(act.shape)}")
            return None, 0.0
        return _predict_with_probe(probe, act)

class ProbeHook:
    """
    Manages the hook for capturing activations and running the probe.
    """
    def __init__(self, model, probe, layer_idx, device="cuda", layer_indexing="hidden_state"):
        self.model = model
        self.probe = probe
        self.layer_idx = layer_idx
        self.device = device
        self.layer_indexing = layer_indexing
        self.hook_handle = None
        self.pre_hook_handle = None
        self.latest_activations = None
        self.latest_prediction = None
        self.latest_confidence = None
        self._attention_mask = None

    def _pre_hook_fn(self, module, args, kwargs=None):
        """
        Pre-hook to capture attention_mask from model inputs.
        This is registered on the full model to intercept forward() inputs.
        """
        # For models called with keyword args (model(**inputs))
        if kwargs and 'attention_mask' in kwargs:
            self._attention_mask = kwargs['attention_mask']
        # Also check positional args
        elif len(args) > 1 and args[1] is not None:
            self._attention_mask = args[1]

    def _hook_fn(self, module, input, output):
        """
        Hook function to capture activations from the target layer.
        Output of a transformer layer is typically (hidden_states, present_key_value_states, ...).
        We extract the hidden_states and find the last real (non-padding) token.
        
        Note: During model.generate(), this hook fires on every autoregressive step
        where hidden_states has seq_len=1 (KV-cache mode). We only capture during
        the prefill pass (seq_len > 1) to get the full-context activation.
        """
        # Determine hidden states
        if isinstance(output, tuple):
            hidden_states = output[0]
        else:
            hidden_states = output
        
        # Skip single-token autoregressive steps during generation
        if hidden_states.size(1) == 1:
            return
            
        # Shape: [batch_size, seq_len, hidden_dim]
        # Use attention_mask to find the last real token (handles both left and right padding)
        if self._attention_mask is not None and self._attention_mask.size(1) == hidden_states.size(1):
            # cumsum on dim=1 gives cumulative count of attended tokens;
            # argmax gives the position of the last attended token
            last_token_indices = self._attention_mask.cumsum(dim=1).argmax(dim=1)
            # Gather the activation for each batch element at its last real token
            batch_activations = []
            for b_idx in range(hidden_states.size(0)):
                batch_activations.append(hidden_states[b_idx, last_token_indices[b_idx], :])
            self.latest_activations = torch.stack(batch_activations, dim=0).detach()
        else:
            # Fallback: assume no padding, take last position
            self.latest_activations = hidden_states[:, -1, :].detach()

    def register(self):
        """
        Registers the hook on the target layer.
        """
        # Assuming model structure: model.model.layers or model.layers
        # Qwen2/3 typically: model.model.layers
        
        layers = None
        # Robustly find layers
        candidates = ["model.layers", "model.model.layers", "transformer.h", "transformer.layers", "layers"]
        
        for candidate in candidates:
            parts = candidate.split(".")
            obj = self.model
            found = True
            for part in parts:
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                else:
                    found = False
                    break
            if found and isinstance(obj, (torch.nn.ModuleList, list, tuple)):
                layers = obj
                print(f"[INFO] Found layers at: {candidate}")
                break
                
        if layers is None:
             # Fallback: search named modules
             print("[WARN] Could not find standard layer path. Searching modules...")
             for name, module in self.model.named_modules():
                 if (name.endswith("layers") or name.endswith("h")) and isinstance(module, torch.nn.ModuleList):
                     layers = module
                     print(f"[INFO] Found layers at: {name}")
                     break
                     
        if layers is None:
             raise ValueError("Could not find '.layers' or similar in model structure.")

        requested_idx = self.layer_idx
        if requested_idx < 0:
            raise ValueError(f"Layer index {requested_idx} is negative.")

        if self.layer_indexing not in {"hidden_state", "module"}:
            raise ValueError(
                f"Unknown layer_indexing='{self.layer_indexing}'. Expected 'hidden_state' or 'module'."
            )

        if self.layer_indexing == "hidden_state":
            # Training uses outputs.hidden_states where:
            # hidden_states[0] = embedding output
            # hidden_states[k] (k>=1) = output after transformer layer (k-1)
            if requested_idx == 0:
                embedding = self._find_embedding_module()
                if embedding is None:
                    raise ValueError(
                        "Layer index 0 requested (embedding output), but could not locate embedding module."
                    )
                self.hook_handle = embedding.register_forward_hook(self._hook_fn)
                self.pre_hook_handle = self.model.register_forward_pre_hook(self._pre_hook_fn, with_kwargs=True)
                print("[INFO] Hook registered on embedding output (hidden_state index: 0)")
                return
            mapped_idx = requested_idx - 1
        else:
            mapped_idx = requested_idx

        if mapped_idx >= len(layers):
            raise ValueError(
                f"Layer index {requested_idx} out of bounds for layer_indexing='{self.layer_indexing}' "
                f"(model has {len(layers)} transformer layers)."
            )

        target_layer = layers[mapped_idx]
        self.hook_handle = target_layer.register_forward_hook(self._hook_fn)
        # Register pre-hook on the full model to capture attention_mask
        self.pre_hook_handle = self.model.register_forward_pre_hook(self._pre_hook_fn, with_kwargs=True)
        print(
            f"[INFO] Hook registered on transformer layer {mapped_idx} "
            f"(requested index: {requested_idx}, indexing: {self.layer_indexing})"
        )

    def _find_embedding_module(self):
        candidates = [
            "model.embed_tokens",
            "model.model.embed_tokens",
            "model.language_model.embed_tokens",
            "model.language_model.model.embed_tokens",
            "language_model.embed_tokens",
            "language_model.model.embed_tokens",
            "embed_tokens",
        ]

        for candidate in candidates:
            obj = self.model
            found = True
            for part in candidate.split("."):
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                else:
                    found = False
                    break
            if found and isinstance(obj, torch.nn.Module):
                print(f"[INFO] Found embedding module at: {candidate}")
                return obj

        print("[WARN] Could not find embedding module via standard paths. Searching modules...")
        for name, module in self.model.named_modules():
            if name.endswith("embed_tokens"):
                print(f"[INFO] Found embedding module at: {name}")
                return module
        return None

    def remove(self):
        if self.hook_handle:
            self.hook_handle.remove()
            self.hook_handle = None
        if self.pre_hook_handle:
            self.pre_hook_handle.remove()
            self.pre_hook_handle = None
            print("[INFO] Hooks removed.")

    def reset(self):
        """Clear per-forward cached state to avoid stale predictions across samples."""
        self.latest_activations = None
        self.latest_prediction = None
        self.latest_confidence = None
        self._attention_mask = None

    def predict(self):
        """
        Runs the probe on the latest captured activations.
        Returns:
            is_error (bool): True if probe predicts error (0), False if correct (1)
            confidence (float): Confidence score
        """
        if self.latest_activations is None:
            return None, 0.0
            
        with torch.no_grad():
            act = self.latest_activations.to(self.device).float()
            is_error, confidence = _predict_with_probe(self.probe, act)

        self.latest_prediction = bool(is_error)
        self.latest_confidence = float(confidence)
        return is_error, confidence
