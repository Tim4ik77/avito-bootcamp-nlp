"""Greedy decoding using the same text backbone, template and LoRA projections as training."""

import csv
import gc
import json
import os

import torch
from peft import PeftModel
from safetensors.torch import load_file
from encode import HERE, SRC, AutoTokenizer, prompt, CFG
from q14 import accelerate, batches
from transformers import AutoModelForCausalLM

EOS = 151645
PAD = 151643


def load():
    base = AutoModelForCausalLM.from_pretrained(
        SRC,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        local_files_only=True,
    )
    assert len(base.model.layers) == 40 and all(
        p.dtype == torch.bfloat16 for p in base.parameters()
    )
    base.config.use_cache = True
    for attr in ["temperature", "top_k", "top_p"]:
        setattr(base.generation_config, attr, None)
    base.generation_config.do_sample = False
    return base


def get_adapter(base, epoch):
    path = HERE / f"epoch{epoch}"
    model = PeftModel.from_pretrained(base, path).eval()
    sd = load_file(path / "adapter_model.safetensors")
    current = {
        name.replace(".default.", "."): p
        for name, p in model.named_parameters()
        if ".lora_" in name
    }
    assert (
        current.keys() == sd.keys()
        and len(sd) == 560
        and sum(v.numel() for v in sd.values()) == 64225280
    )
    assert all(torch.equal(current[k].cpu(), v) for k, v in sd.items())
    print("verified adapter", epoch, flush=True)
    assert all(torch.isfinite(v).all() for v in sd.values())
    accelerate(base)
    return model


def generate(base, tok, encoded, batch):
    width = max(len(encoded[i]) for i in batch)
    ids = torch.tensor(
        [[PAD] * (width - len(encoded[i])) + encoded[i] for i in batch], device="cuda"
    )
    lens = torch.tensor([len(encoded[i]) for i in batch], device="cuda")
    mask = (torch.arange(width, device="cuda")[None, :] >= width - lens[:, None]).long()
    seq = base.generate(
        input_ids=ids,
        attention_mask=mask,
        use_cache=True,
        do_sample=False,
        eos_token_id=EOS,
        pad_token_id=PAD,
        max_new_tokens=CFG["max_new_tokens"],
        logits_to_keep=1,
    )
    results = []
    for i, ts in zip(batch, seq[:, width:].tolist()):
        stopped = EOS in ts
        if stopped:
            ts = ts[: ts.index(EOS)]
        raw = tok.decode(ts, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        results.append(dict(index=i, raw=raw, stopped=stopped))
    return results


def run_batch(base, tok, encoded, batch):
    try:
        return generate(base, tok, encoded, batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    print("smaller batch", len(batch), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    return run_batch(base, tok, encoded, batch[:mid]) + run_batch(base, tok, encoded, batch[mid:])


@torch.inference_mode()
def predict():
    tok = AutoTokenizer.from_pretrained(SRC)
    assert tok.eos_token_id == EOS and tok.pad_token_id == PAD
    with open(os.environ["PRICE_CLEAN"], encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src, strict=True))
    encoded = [prompt(tok, r["vertical"], json.loads(r["payload"])) for r in rows]
    base = load()
    model = get_adapter(base, 2)
    assert not base.training and not model.training
    order = list(batches(list(range(len(rows))), list(map(len, encoded)), 6912))
    order.reverse()
    with open(os.environ["PRICE_OUT"], "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        for j, batch in enumerate(order, 1):
            for item in run_batch(base, tok, encoded, batch):
                r = rows[item["index"]]
                writer.writerow([r["chat_id"], item["raw"] if item["stopped"] else "NONE"])
            if j % 10 == 0:
                print(j, len(order), flush=True)


if __name__ == "__main__":
    predict()
