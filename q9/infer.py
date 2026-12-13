"""Decode the final NF4 + LoRA adapter on cleaned input, using original IDs."""

import csv
import hashlib
import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from model import load
from formats import example, decode


def greedy_predictions(model, tok, data, method):
    encoded = sorted(
        ((example(r, method, tok, False), r) for r in data), key=lambda pair: len(pair[0])
    )
    i = 0
    while i < len(encoded):
        j = i + 1
        while j < len(encoded) and j - i < 8 and (j - i + 1) * len(encoded[j][0]) <= 1536:
            j += 1
        batch = encoded[i:j]
        width = len(batch[-1][0])
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long, device="cuda")
        attention = torch.zeros_like(ids)
        for n, (prefix, _) in enumerate(batch):
            ids[n, -len(prefix) :] = torch.tensor(prefix, device="cuda")
            attention[n, -len(prefix) :] = 1
        output = model.generate(
            input_ids=ids,
            attention_mask=attention,
            use_cache=True,
            do_sample=False,
            max_new_tokens=width + 128 if method == "tag" else 128,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        for (_, r), tokens in zip(batch, output[:, width:].tolist()):
            stopped = tok.eos_token_id in tokens
            if stopped:
                tokens = tokens[: tokens.index(tok.eos_token_id)]
            raw = tok.decode(tokens, skip_special_tokens=True)
            yield {
                "chat_id": r["chat_id"],
                "prediction": decode(r, method, raw),
                "raw": raw,
                "finish_reason": "stop" if stopped else "length",
            }
        i = j


if __name__ == "__main__":
    folder = Path(os.environ["PRICE_WORK"]) / "q4_plus_val"
    meta = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    adapter = folder / "adapter"
    assert (
        hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
        == meta["final_sha256"]
    )
    base, tok = load("q4")
    model = PeftModel.from_pretrained(base, adapter).eval()
    with open(os.environ["PRICE_CLEAN"], encoding="utf-8-sig", newline="") as src:
        data = list(csv.DictReader(src, strict=True))
    with (
        torch.inference_mode(),
        open(os.environ["PRICE_OUT"], "w", encoding="utf-8", newline="") as out,
    ):
        w = csv.writer(out)
        w.writerow(["chat_id", "target_price"])
        for r in greedy_predictions(model, tok, data, "plain"):
            w.writerow([r["chat_id"], r["prediction"] if r["finish_reason"] == "stop" else "NONE"])
