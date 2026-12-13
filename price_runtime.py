"""Shared training loop and per-category price selection for ruRoberta and Qwen2.5."""

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

CATEGORIES = ("Goods", "Transport", "Realty", "Services")
SEED = 42


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def work():
    return Path(os.environ["PRICE_WORK"])


def read_data(split):
    path = (
        Path(os.environ["PRICE_TEST"])
        if split == "test"
        else Path(os.environ["PRICE_DATA"]) / f"{split}.csv"
    )
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    # Training uses each row separately, including repeated IDs in the source train.csv.
    if (
        rows.empty
        or (split != "train" and not rows.chat_id.is_unique)
        or (rows.chat_id == "").any()
    ):
        raise ValueError(f"Missing or duplicate chat_id in {path}")
    if not rows.vertical.isin(CATEGORIES).all():
        raise ValueError(f"Unknown category in {path}")
    return rows


@dataclass(frozen=True)
class Candidate:
    score: float = -1e9
    span: str = "NONE"


def calibrate(rows, candidates, grid):
    """Choose the first F1 maximizer on each ordered grid, preserving strict score > cutoff."""
    thresholds, metrics = {}, []
    for category in CATEGORIES:
        sub = rows.loc[rows.vertical == category]
        if sub.empty:
            raise ValueError(f"Validation lacks {category}")
        choices = [candidates[key] for key in sub.chat_id]
        texts = np.array([c.span for c in choices])
        scores = np.array([c.score for c in choices])
        gold = sub.target.to_numpy()
        valid = texts != "NONE"
        positive = (scores[:, None] > grid) & valid[:, None]
        total = (gold != "NONE").sum() + positive.sum(axis=0)
        hits = positive[texts == gold].sum(axis=0)
        f1 = 2 * hits / np.maximum(total, 1)
        best = int(f1.argmax())
        thresholds[category] = float(grid[best])
        metrics.append(float(f1[best]))
        print(f"{category} threshold={grid[best]:.2f} F1={metrics[-1]:.5f}")
    return thresholds, sum(metrics) / len(metrics)


def selected(rows, candidates, thresholds):
    for row in rows.itertuples(index=False):
        result = candidates[row.chat_id]
        yield result.span if result.score > thresholds[row.vertical] else "NONE"


def save_validation(rows, candidates, thresholds, prefix):
    report = rows[["chat_id", "vertical", "target"]].copy()
    report[prefix + "_score"] = [candidates[key].score for key in rows.chat_id]
    report[prefix + "_span"] = [candidates[key].span for key in rows.chat_id]
    report[prefix + "_pred"] = list(selected(rows, candidates, thresholds))
    name = "qwen" if prefix == "llm" else "qa"
    report.to_csv(work() / f"val_results_{name}.csv", index=False)
    (work() / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")


def export(rows, candidates):
    limits = json.loads((work() / "thresholds.json").read_text(encoding="utf-8"))
    rows[["chat_id"]].assign(target_price=list(selected(rows, candidates, limits))).to_csv(
        os.environ["PRICE_OUT"], index=False, encoding="utf-8"
    )


def fit(
    model, loader, optimizer, loss_fn, *, epochs, accumulation, device, warmup=0.1, on_epoch=None
):
    """One optimizer step per group of microbatches, followed by optional validation."""
    steps = math.ceil(len(loader) / accumulation) * epochs
    schedule = get_cosine_schedule_with_warmup(optimizer, int(steps * warmup), steps)
    mixed = device == "cuda"
    scale = torch.amp.GradScaler("cuda", enabled=mixed)
    params = [p for p in model.parameters() if p.requires_grad]
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        # tqdm.auto may initialize a re-iterable loader twice, consuming two sampler seeds.
        progress = tqdm(
            enumerate(loader, 1), total=len(loader), desc=f"Epoch {epoch}/{epochs}", mininterval=5
        )
        for step, batch in progress:
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device, dtype=torch.float16, enabled=mixed):
                loss = loss_fn(model, inputs) / accumulation
            scale.scale(loss).backward()
            if step % accumulation and step != len(loader):
                continue
            scale.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scale.step(optimizer)
            scale.update()
            schedule.step()
            optimizer.zero_grad()
            if step % 100 == 0 or step == len(loader):
                progress.set_postfix(loss=float(loss.detach()) * accumulation)
        if on_epoch:
            on_epoch(epoch)
