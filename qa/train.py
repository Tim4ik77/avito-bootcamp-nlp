"""Fine-tune ruRoberta and save the epoch with the strongest calibrated validation F1."""

import os
from functools import partial

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from pipeline import DEVICE, checkpoint, collate, predict, windows
from price_runtime import calibrate, fit, read_data, save_validation, seed, work

EPOCHS = 3


def optimizer_for(model):
    regular, exempt = [], []
    for name, parameter in model.named_parameters():
        group = exempt if "bias" in name or "LayerNorm.weight" in name else regular
        group.append(parameter)
    return torch.optim.AdamW(
        [{"params": regular, "weight_decay": 0.01}, {"params": exempt, "weight_decay": 0.0}],
        lr=2e-5,
        fused=DEVICE == "cuda",
    )


def train():
    seed()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    source = checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
    examples, _ = windows(read_data("train"), tokenizer, training=True)
    validation = read_data("val")
    val_windows = windows(validation, tokenizer)
    loader = DataLoader(
        examples,
        batch_size=8,
        shuffle=True,
        pin_memory=DEVICE == "cuda",
        collate_fn=partial(collate, pad=tokenizer.pad_token_id),
        num_workers=0 if os.name == "nt" else 2,
    )
    model = AutoModelForQuestionAnswering.from_pretrained(source).to(DEVICE)
    model.gradient_checkpointing_disable()
    best = -1.0

    def validate(epoch):
        nonlocal best
        results = predict(model, val_windows, tokenizer.pad_token_id)
        thresholds, score = calibrate(validation, results, np.linspace(-4, 6, 201))
        print(f"Epoch {epoch} validation Macro-F1 {score:.5f}")
        if score > best:
            best = score
            model.save_pretrained(work())
            tokenizer.save_pretrained(work())
            save_validation(validation, results, thresholds, "qa")
            (work() / "best_epoch.txt").write_text(str(epoch), encoding="utf-8")

    fit(
        model,
        loader,
        optimizer_for(model),
        lambda net, batch: net(**batch).loss,
        epochs=EPOCHS,
        accumulation=2,
        device=DEVICE,
        on_epoch=validate,
    )


if __name__ == "__main__":
    train()
