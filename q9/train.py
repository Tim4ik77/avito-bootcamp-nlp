"""Stage 1. Fit a new 9B NF4 adapter for one epoch on cleaned train."""

import csv
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from formats import example
from model import MODEL, load

HERE = Path(os.environ["PRICE_WORK"])


def rows(split, root=HERE):
    with (root / "data" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def batches(lengths, epoch):
    rng = random.Random(231 + epoch)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    output = []
    for k in range(0, len(order), 128):
        batch = []
        for i in sorted(order[k : k + 128], key=lengths.__getitem__):
            if batch and (len(batch) + 1) * lengths[i] > 768:
                output.append(batch)
                batch = []
            batch.append(i)
        if batch:
            output.append(batch)
    rng.shuffle(output)
    return output


def loss_for_batch(base, records, pad, checkpoint_head=True):
    length = max(len(p) + len(a) for p, a in records)
    ids = torch.full((len(records), length), pad, device="cuda", dtype=torch.long)
    mask = torch.zeros_like(ids)
    learn = torch.zeros_like(ids, dtype=torch.bool)
    for i, (p, a) in enumerate(records):
        n = len(p) + len(a)
        ids[i, :n] = torch.tensor(p + a, device="cuda")
        mask[i, :n] = 1
        learn[i, len(p) : n] = True
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    selected = hidden[:, :-1][learn[:, 1:]]
    labels = ids[:, 1:][learn[:, 1:]]

    def token_loss(h, y):
        return F.cross_entropy(base.lm_head(h).float(), y, reduction="sum")

    return sum(
        checkpoint(token_loss, h, y, use_reentrant=False) if checkpoint_head else token_loss(h, y)
        for h, y in zip(selected.split(96), labels.split(96))
    ) / len(labels)


def main():
    out = HERE / "runs/q4/plain/-1"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return
    torch.manual_seed(231)
    base, tok = load("q4", MODEL)
    torch.manual_seed(231)
    targets = ["q_proj", "v_proj", "up_proj", "down_proj"]
    model = get_peft_model(
        base,
        LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=targets
        ),
    )
    learned = {n: p for n, p in model.named_parameters() if p.requires_grad}
    for p in learned.values():
        p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    data = [example(r, "plain", tok, True) for r in rows("train")]
    lengths = [len(p) + len(a) for p, a in data]
    assert len(data) == 19831 and sum(p.numel() for p in learned.values()) == 9502720
    opt = torch.optim.AdamW(learned.values(), lr=1e-4)
    restart = out / "resume.pt"
    completed = 0
    if restart.exists():
        state = torch.load(restart, map_location="cpu", weights_only=True)
        completed = state["batches"]
        with torch.no_grad():
            for n, p in learned.items():
                p.copy_(state["params"][n])
        opt.load_state_dict(state["opt"])
        del state
    order = batches(lengths, 0)
    for i in range(completed, len(order), 4):
        group = order[i : i + 4]
        opt.zero_grad(set_to_none=True)
        for ix in group:
            length = max(lengths[j] for j in ix)
            with torch.autograd.graph.save_on_cpu() if length > 768 else nullcontext():
                loss = loss_for_batch(base, [data[j] for j in ix], tok.pad_token_id)
            (loss / len(group)).backward()
        torch.nn.utils.clip_grad_norm_(learned.values(), 1.0, error_if_nonfinite=True)
        opt.step()
        end = i + len(group)
        if end % 100 == 0 or end == len(order):
            torch.save(
                dict(
                    batches=end,
                    params={n: p.detach().cpu() for n, p in learned.items()},
                    opt=opt.state_dict(),
                ),
                out / "writing.pt",
            )
            os.replace(out / "writing.pt", restart)
            print("train", end, len(order), float(loss.detach()), flush=True)
    model.save_pretrained(out / "adapter", save_embedding_layers=False)
    (out / "complete.json").write_text(
        json.dumps(
            dict(
                train_rows=len(data),
                epochs=1,
                lr=1e-4,
                max_tokens=max(lengths),
                model=MODEL,
                seed=231,
            )
        )
    )
    restart.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
