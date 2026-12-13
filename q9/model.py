import json
from pathlib import Path

import bitsandbytes as bnb
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def load(quant, checkpoint=MODEL):
    if quant != "q4" or checkpoint != MODEL:
        raise ValueError("This recipe requires Qwen3.5-9B NF4")
    source = Path(
        snapshot_download(
            checkpoint,
            revision=REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(source)
    config = AutoConfig.from_pretrained(source).get_text_config()
    config.use_cache = False
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    expected = set(dict(model.named_parameters(remove_duplicate=False)))
    loaded = set()
    for shard in sorted(set(index.values())):
        with safe_open(source / shard, framework="pt", device="cpu") as src:
            for name in src.keys():
                key = name.replace("model.language_model.", "model.")
                if key not in expected:
                    continue
                owner, attr = key.rsplit(".", 1)
                layer = model.get_submodule(owner)
                value = src.get_tensor(name)
                if isinstance(layer, nn.Linear) and attr == "weight" and owner != "lm_head":
                    replacement = bnb.nn.Linear4bit(
                        layer.in_features,
                        layer.out_features,
                        bias=False,
                        compute_dtype=torch.bfloat16,
                        quant_type="nf4",
                    )
                    replacement.weight = bnb.nn.Params4bit(
                        value, requires_grad=False, quant_type="nf4", module=replacement
                    ).to("cuda")
                    replacement.bias = layer.bias
                    parent, slot = owner.rsplit(".", 1)
                    setattr(model.get_submodule(parent), slot, replacement)
                else:
                    setattr(
                        layer,
                        attr,
                        nn.Parameter(value.to("cuda", torch.bfloat16), requires_grad=False),
                    )
                loaded.add(key)
    if expected - loaded == {"lm_head.weight"} and config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
        loaded.add("lm_head.weight")
    if expected != loaded:
        raise ValueError(f"Missing checkpoint parameters: {sorted(expected - loaded)}")
    for module in model.modules():
        for key, value in module.named_buffers(recurse=False):
            if value.device.type == "cpu":
                setattr(module, key, value.to("cuda"))
    return model, tokenizer
