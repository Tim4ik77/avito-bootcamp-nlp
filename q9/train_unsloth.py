"""Use Unsloth's single-projection LoRA kernel with the original NF4 loader.

The winning recipe leaves k_proj and gate_proj frozen, so joint QKV and
three-projection MLP kernels requiring adapters on all projections don't fit.
"""

import os
from types import MethodType

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
import unsloth
from unsloth.kernels.fast_lora import LoRA_W, get_lora_parameters


def project(layer, x):
    return LoRA_W.apply(x, *get_lora_parameters(layer))


def accelerate_model(model):
    layers = [m for m in model.modules() if hasattr(m, "lora_A")]
    expected = {4096: 9502720, 2560: 6946816}
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != expected.get(
        model.config.hidden_size
    ):
        raise ValueError("Unexpected Qwen3.5 adapter size")
    for layer in layers:
        if layer.base_layer.bias is not None or not layer.base_layer.weight.quant_state.nested:
            raise ValueError("Expected bias-free, double-quantized NF4 projection")
        layer.forward = MethodType(project, layer)
    print("Unsloth", unsloth.__version__, "LoRA_W layers", len(layers))
    return unsloth.__version__
