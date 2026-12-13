"""Fit one QLoRA adapter and calibrate the price threshold on validation."""

import gc
import os
import random
from functools import partial

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from pipeline import SYSTEM_PROMPT, backbone, checkpoint, encode, predict, tokenizer_for
from price_runtime import SEED, calibrate, fit, read_data, save_validation, seed, work


def training_item(row, tokenizer):
    prefix = encode(row, tokenizer).ids
    answer = tokenizer.encode(row.target, add_special_tokens=False) + [tokenizer.eos_token_id]
    return torch.tensor(prefix + answer), torch.tensor([-100] * len(prefix) + answer)


def batches(samples):
    """Shuffle groups of similarly sized examples, two per GPU microbatch."""
    rng = random.Random(SEED)
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    pairs = []
    for pos in range(0, len(samples), 100):
        block = sorted(indices[pos : pos + 100], key=lambda i: len(samples[i][0]), reverse=True)
        pairs.extend(block[j : j + 2] for j in range(0, len(block), 2))
    rng.shuffle(pairs)
    return pairs


def collate(batch, pad):
    tokens, labels = zip(*batch)
    return {
        "input_ids": pad_sequence(tokens, batch_first=True, padding_value=pad),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
    }


def answer_loss(model, batch):
    # Right padding never precedes a supervised token in this causal model.
    base = model.get_base_model()
    states = base.model(input_ids=batch["input_ids"], use_cache=False).last_hidden_state
    targets = batch["labels"][:, 1:]
    valid = targets != -100
    logits = base.lm_head(states[:, :-1][valid])
    return torch.nn.functional.cross_entropy(logits.float(), targets[valid])


def train():
    import bitsandbytes as bnb

    seed()
    path = checkpoint()
    tokenizer = tokenizer_for(path)
    samples = [training_item(r, tokenizer) for r in read_data("train").itertuples(index=False)]
    adapter = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(backbone(path), adapter)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    loader = DataLoader(
        samples,
        batch_sampler=batches(samples),
        collate_fn=partial(collate, pad=tokenizer.pad_token_id),
        pin_memory=True,
        num_workers=0 if os.name == "nt" else 2,
    )
    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01
    )
    fit(model, loader, optimizer, answer_loss, epochs=1, accumulation=8, device="cuda", warmup=0.05)
    model.save_pretrained(work(), save_embedding_layers=False)
    tokenizer.save_pretrained(work())
    (work() / "system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
    del optimizer, loader, samples
    gc.collect()
    torch.cuda.empty_cache()
    model.gradient_checkpointing_disable()
    validation = read_data("val")
    candidates = predict(model, tokenizer, validation)
    limits, score = calibrate(validation, candidates, np.linspace(-3, 3, 121))
    print(f"Validation Macro-F1 {score:.5f}")
    save_validation(validation, candidates, limits, "llm")


if __name__ == "__main__":
    train()
