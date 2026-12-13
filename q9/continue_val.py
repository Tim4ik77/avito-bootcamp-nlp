"""One extra pass of the best existing 9B NF4 adapter over non-test validation data."""

import csv
import hashlib
import json
import os
from pathlib import Path
import time
from contextlib import nullcontext

HERE = Path(os.environ["PRICE_WORK"])
DATA = Path(os.environ["PRICE_DATA"])
SOURCE = HERE / "runs/q4/plain/-1"
OUT = HERE / "q4_plus_val"

LR = 3e-5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src, strict=True))
    data = {r["chat_id"]: r for r in rows}
    assert len(data) == len(rows) and all(data)
    return data


def training_rows():
    val = read(HERE / "data/val.csv")
    raw = read(DATA / "val.csv")
    test = read(HERE / "data/test.csv")
    original = read(HERE / "data/train.csv")
    assert val.keys() == raw.keys() and len(val) == 3621 and len(test) == 3349
    assert len(original) == 19831 and not original.keys() & val.keys()
    assert all(r["target"] == raw[i]["target"] for i, r in val.items())
    held = {r["group"] for r in test.values()}
    fit = [r for i, r in val.items() if i not in test and r["group"] not in held]
    assert len(fit) == 3620 and not held.intersection(r["group"] for r in original.values())
    return fit


def train():
    portable = os.getenv("PRICE_PORTABLE") == "1"
    if not portable:
        from train_unsloth import accelerate_model
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from model import load, MODEL, REVISION
    from formats import SYSTEM, RULES, example
    from train import batches, loss_for_batch

    fit = training_rows()
    prompt = SYSTEM + " " + RULES["plain"]

    source = SOURCE / "adapter/adapter_model.safetensors"
    recipe = dict(
        model=MODEL,
        revision=REVISION,
        source=str(SOURCE.relative_to(HERE)),
        initial_sha256=digest(source),
        val_sha256=digest(HERE / "data/val.csv"),
        ids_sha256=hashlib.sha256(json.dumps([r["chat_id"] for r in fit]).encode()).hexdigest(),
        prompt=prompt,
        lr=LR,
        rows=len(fit),
        extra_epochs=1,
        seed=232,
    )
    info = OUT / "recipe.json"
    if info.exists() and json.loads(info.read_text(encoding="utf8")) != recipe:
        raise ValueError("Inputs changed, refusing to reuse this run")
    info.write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf8")
    torch.manual_seed(232)
    base, tok = load("q4", MODEL)
    model = PeftModel.from_pretrained(base, SOURCE / "adapter", is_trainable=True)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    weights = load_file(source)
    assert {n.replace(".default.", ".") for n in params} == weights.keys()
    for name, p in params.items():
        assert torch.equal(p.detach().cpu(), weights[name.replace(".default.", ".")])
    print(time.ctime(), "verified", len(params), "source tensors", flush=True)
    del weights
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if not portable:
        accelerate_model(model)
    data = [example(row, "plain", tok, True) for row in fit]
    lengths = [len(p) + len(a) for p, a in data]
    order = batches(lengths, 1)
    opt = torch.optim.AdamW(params.values(), lr=LR)
    resume = OUT / "resume.pt"
    start = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert params.keys() == state["params"].keys()
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(state["params"][name])
        opt.load_state_dict(state["opt"])
        start = state["end"]
        del state
    print(
        time.ctime(),
        "rows",
        len(data),
        "batches",
        len(order),
        "max tokens",
        max(lengths),
        "resume",
        start,
    )
    for i in range(start, len(order), 4):
        group = order[i : i + 4]
        opt.zero_grad(set_to_none=True)
        for ix in group:
            length = max(lengths[j] for j in ix)
            tokens = length * len(ix)
            keep = 0 if tokens > 768 else min(len(base.model.layers), 16384 // tokens)
            for n, layer in enumerate(base.model.layers):
                layer.gradient_checkpointing = n >= keep
            with torch.autograd.graph.save_on_cpu() if length > 768 else nullcontext():
                loss = loss_for_batch(base, [data[j] for j in ix], tok.pad_token_id, length > 768)
            (loss / len(group)).backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        opt.step()
        end = i + len(group)
        if end in (4, 20) or end % 100 == 0 or end == len(order):
            print(
                time.ctime(),
                end,
                "/",
                len(order),
                float(loss.detach()),
                torch.cuda.max_memory_allocated() // 2**20,
                "MiB",
                flush=True,
            )
        if end % 100 == 0 or end == len(order):
            torch.save(
                dict(
                    end=end,
                    opt=opt.state_dict(),
                    params={n: p.detach().cpu() for n, p in params.items()},
                ),
                OUT / "pending.pt",
            )
            os.replace(OUT / "pending.pt", resume)
    model.save_pretrained(OUT / "adapter", save_embedding_layers=False)
    final = OUT / "adapter/adapter_model.safetensors"
    after = load_file(final)
    before = load_file(source)
    assert after.keys() == before.keys() and digest(source) == recipe["initial_sha256"]
    changed = sum(not torch.equal(after[n], before[n]) for n in before)
    assert changed and all(p.isfinite().all() for p in after.values())
    recipe.update(final_sha256=digest(final), changed=changed, batches=len(order))
    (OUT / "complete.json").write_text(
        json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(time.ctime(), "trained", changed, "changed tensors")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if not (OUT / "complete.json").exists():
        train()
