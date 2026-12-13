"""Two deterministic training passes with length-aware batching and atomic recovery."""

import json
import math
import random
import time
from pathlib import Path

import torch

from q14 import (
    HERE,
    CFG,
    DATA_SHA,
    build,
    accelerate,
    data as examples,
    batches as chunks,
    clean,
    loss,
)

SEED = CFG["seed"]
STATE = HERE / "resume.pt"
EPOCHS = 2
GROUP = 32
SIGNATURE = (CFG, DATA_SHA, EPOCHS, GROUP, SEED)


def plan(lengths, epoch, budget):
    ids = list(range(len(lengths)))
    rng = random.Random(SEED + epoch)
    rng.shuffle(ids)
    batches = []
    for start in range(0, len(ids), 512):
        batches.extend(chunks(ids[start : start + 512], lengths, budget))
    rng.shuffle(batches)
    groups = []
    pending = []
    count = 0
    for b in batches:
        pending.append(b)
        count += len(b)
        if count >= GROUP:
            groups.append(pending)
            pending = []
            count = 0
    if pending:
        if count < GROUP // 2:
            groups[-1].extend(pending)
        else:
            groups.append(pending)
    assert sorted(i for g in groups for b in g for i in b) == list(range(len(ids)))
    return groups


def accumulate(base, data, lengths, group, cap, safe):
    nt = sum(len(data[i][1]) for b in group for i in b)
    total = 0.0
    for original in group:
        for batch in chunks(original, lengths, 512) if safe else [original]:
            width = max(lengths[i] for i in batch)
            v = loss(base, [data[i] for i in batch], 0 if safe or width > 1800 else cap, safe) / nt
            v.backward()
            total = total + v.detach()
    return total


def save(params, opt, step, policy):
    tmp = STATE.with_suffix(".tmp")
    torch.save(
        dict(
            signature=SIGNATURE,
            step=step,
            policy=policy,
            optimizer=opt.state_dict(),
            params={k: p.detach().cpu() for k, p in params.items()},
        ),
        tmp,
    )
    tmp.replace(STATE)


def train():
    data, lengths = examples()
    assert len(data) == 23451
    base, model, params, opt = build()
    accelerate(base)
    start = 0
    if STATE.exists():
        state = torch.load(STATE, map_location="cpu", weights_only=True)
        assert state["signature"] == SIGNATURE and params.keys() == state["params"].keys()
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(state["params"][k])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        budget, cap = state["policy"]
        del state
    else:
        budget, cap = json.loads((Path(__file__).with_name("policy.json")).read_text())
    plans = [plan(lengths, e, budget) for e in range(EPOCHS)]
    steps = sum(map(len, plans))
    print(
        "Qwen3-14B BF16 LoRA r16",
        len(data),
        "rows",
        sum(lengths),
        "tokens/epoch",
        budget,
        cap,
        "steps",
        list(map(len, plans)),
        "resume",
        start,
    )
    warm = round(0.04 * steps)
    t0 = time.monotonic()
    step = 0
    count = 0
    recent = []
    torch.cuda.reset_peak_memory_stats()
    for epoch, groups in enumerate(plans, 1):
        for j, group in enumerate(groups, 1):
            step += 1
            if step <= start:
                continue
            lr = 1.0e-4 * (
                step / warm
                if step < warm
                else 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (steps - warm))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            oom = False
            try:
                ce = accumulate(base, data, lengths, group, cap, False)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom:
                print("retry with full checkpointing", step)
                clean(opt)
                ce = accumulate(base, data, lengths, group, 0, True)
            gn = torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True, foreach=True
            )
            opt.step()
            count += sum(map(len, group))
            recent.append(ce)
            if step == start + 1:
                assert next(p for k, p in params.items() if "lora_B" in k).abs().max() > 0
            if step <= start + 3 or step % 10 == 0 or j == len(groups):
                mean = torch.stack(recent).mean().item()
                recent.clear()
                assert math.isfinite(mean)
                elapsed = time.monotonic() - t0
                print(
                    f"{time.strftime('%H:%M:%S', time.gmtime())} UTC epoch {epoch} {j}/{len(groups)} step {step}/{steps} "
                    f"loss={mean:.5f} norm={gn.item():.4f} lr={lr:.3g} rows={count} rows/s={count / elapsed:.2f} "
                    f"peak={torch.cuda.max_memory_allocated() // 2**20}MiB eta_min={(steps - step) * elapsed / (step - start) / 60:.1f}"
                )
                torch.cuda.reset_peak_memory_stats()
            if j == len(groups) or step == start + 3:
                out = HERE / (f"epoch{epoch}" if j == len(groups) else "first_steps")
                model.save_pretrained(out, save_embedding_layers=False)
                assert (out / "adapter_model.safetensors").stat().st_size > 250_000_000
                print("saved", out)
            if step % 50 == 0 or step == start + 3 or j == len(groups):
                save(params, opt, step, (budget, cap))
    print("completed", steps, "steps")


if __name__ == "__main__":
    train()
