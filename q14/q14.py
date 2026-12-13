"""Training path for a frozen Qwen3-14B BF16 backbone and fp32 LoRA."""

from contextlib import nullcontext
import gc
from types import MethodType
import torch
import torch.nn.functional as F
from peft import get_peft_model, LoraConfig
from transformers import AutoModelForCausalLM
from encode import HERE, SRC, CFG, DATA_SHA


def data():
    # Owned cache from encode.py
    raw, prompt, ex = torch.load(HERE / "tokens.pt", weights_only=True, map_location="cpu")
    assert (raw, prompt, len(ex)) == (DATA_SHA, CFG["prompt_sha256"], 23451)
    return ex, [len(x) + len(y) for x, y in ex]


def build():
    torch.manual_seed(CFG["seed"])
    base = AutoModelForCausalLM.from_pretrained(
        SRC,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        local_files_only=True,
    )
    assert all(p.dtype == torch.bfloat16 for p in base.parameters())
    assert not getattr(base, "is_quantized", False)
    assert len(base.model.layers) == 40 and not base.config.tie_word_embeddings
    base.config.use_cache = False
    base.name_or_path = CFG["model"]
    base.config._name_or_path = CFG["model"]
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=CFG["lora_r"],
            lora_alpha=CFG["lora_alpha"],
            lora_dropout=CFG["lora_dropout"],
            target_modules=CFG["target_modules"],
            bias="none",
            revision=CFG["model_revision"],
        ),
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": False}
    )
    model.train()
    base.model.embed_tokens.cpu()
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    assert all(p.is_cuda and p.dtype == torch.float32 and "lora_" in k for k, p in params.items())
    assert sum(p.numel() for p in params.values()) == 64225280
    torch.cuda.empty_cache()
    print(
        "loaded BF16, CPU embedding, fp32 adapter",
        len(params),
        torch.cuda.memory_allocated() // 2**20,
        "MiB",
    )
    opt = torch.optim.AdamW(
        params.values(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"], fused=True
    )
    return base, model, params, opt


def project(self, x, *args, **kwargs):
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    z = F.linear(self.lora_dropout.default(flat), self.lora_A.default.weight.to(x.dtype))
    return torch.addmm(
        self.base_layer(flat),
        z,
        self.lora_B.default.weight.to(x.dtype).T,
        alpha=self.scaling["default"],
    ).view(*shape, -1)


def norm(self, x):
    return F.rms_norm(x, (x.shape[-1],), self.weight, self.variance_epsilon)


def chunk_mlp(self, x):
    if x.shape[1] <= 3200:
        return self.original_forward(x)
    from torch.utils.checkpoint import checkpoint

    return torch.cat(
        [
            checkpoint(self.original_forward, part, use_reentrant=False)
            for part in x.split(1024, dim=1)
        ],
        dim=1,
    )


def accelerate(base):
    n = 0
    for m in base.modules():
        if hasattr(m, "lora_A"):
            assert m.base_layer.bias is None and not m.merged
            m.forward = MethodType(project, m)
            n += 1
        elif type(m).__name__ == "Qwen3RMSNorm":
            m.forward = MethodType(norm, m)
        elif type(m).__name__ == "Qwen3MLP":
            m.original_forward = m.forward
            m.forward = MethodType(chunk_mlp, m)
    assert n == 280


def clean(opt):
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()


def batches(group, lens, budget):
    batch = []
    for i in sorted(group, key=lens.__getitem__):
        if batch and (len(batch) + 1) * lens[i] > budget:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def loss(base, examples, cap, safe=False):
    width = max(len(x) + len(y) for x, y in examples)
    tokens = len(examples) * width
    keep = 0 if safe else min(40, int(40 * max(0, cap - 0.10 * max(0, tokens - cap)) / tokens))
    for j, layer in enumerate(base.model.layers):
        layer.gradient_checkpointing = j >= keep
    ids = torch.tensor([p + y + [151643] * (width - len(p) - len(y)) for p, y in examples])
    idx = torch.tensor(
        [
            b * width + i
            for b, (x, y) in enumerate(examples)
            for i in range(len(x) - 1, len(x) + len(y) - 1)
        ]
    )
    labels = ids.view(-1)[idx + 1].cuda()
    embeds = base.model.embed_tokens(ids).cuda()
    # All labels precede right padding, so the built-in triangular mask suffices.
    offload = width > 2700 or (safe and width > 1000)
    with torch.autograd.graph.save_on_cpu() if offload else nullcontext():
        h = base.model(inputs_embeds=embeds, use_cache=False).last_hidden_state
        h = h.flatten(0, 1).index_select(0, idx.cuda())
    return F.cross_entropy(base.lm_head(h).float(), labels, reduction="sum")
