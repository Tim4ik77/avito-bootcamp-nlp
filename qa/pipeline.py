"""Token windows and constrained answer spans for ruRoberta-large."""

import json
from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np
import torch
from huggingface_hub import snapshot_download
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from price_runtime import Candidate

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def checkpoint():
    return snapshot_download(
        "ai-forever/ruRoberta-large",
        revision="5192d064ca6ac67c14c40e017ce41612e010f05f",
        allow_patterns=[
            "*.safetensors",
            "pytorch_model.bin",
            "*.json",
            "*.jinja",
            "*.txt",
            "*.model",
        ],
    )


@dataclass
class Window:
    key: str
    ids: list[int]
    # Each buyer token maps to its message number and character interval.
    offsets: dict[int, tuple[int, int, int]]
    label: tuple[int, int] | None = None


def dialogue(row):
    chunks = [f"Категория: {row.vertical}"]
    length = len(chunks[0])
    buyer = []
    for msg in json.loads(row.payload):
        prefix = "\nПродавец: " if msg["side"] else "\nПокупатель: "
        text = msg["text"]
        start = length + len(prefix)
        length = start + len(text)
        if not msg["side"]:
            buyer.append((start, length))
        chunks.extend((prefix, text))
    return "".join(chunks), buyer


def find_label(text, intervals, price):
    """Prefer the last occurrence with complete number or word boundaries."""
    if not price or price == "NONE":
        return None
    left = str.isdigit if price[0].isdigit() else str.isalnum
    right = str.isdigit if price[-1].isdigit() else str.isalnum
    fallback = None
    for start, end in reversed(intervals):
        stop = end
        while (at := text.rfind(price, start, stop)) != -1:
            after = at + len(price)
            if (at == start or not left(text[at - 1])) and (after == end or not right(text[after])):
                return at, after
            fallback = fallback or (at, after)
            stop = after - 1
    return fallback


def buyer_tokens(offsets, intervals):
    for token, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        for msg, (lo, hi) in enumerate(intervals):
            if lo >= end:
                break
            if hi > start:
                if hi > lo:
                    yield token, (msg, max(start, lo), min(end, hi))
                break


def training_label(offsets, answer):
    # Token zero is the no-answer position, including partially visible answers.
    if answer is not None:
        start, end = answer
        hits = [i for i, (_, lo, hi) in offsets.items() if lo < end and hi > start]
        if hits and offsets[hits[0]][1] <= start and offsets[hits[-1]][2] >= end:
            return hits[0], hits[-1]
    return 0, 0


def windows(rows, tokenizer, training=False):
    items, texts = [], {}
    for row in tqdm(rows.itertuples(index=False), total=len(rows), desc="Tokenizing"):
        text, intervals = dialogue(row)
        answer = None
        if training and row.target != "NONE":
            answer = find_label(text, intervals, row.target)
            if answer is None:
                continue
        if not training:
            texts[row.chat_id] = text
        encoded = tokenizer(
            text,
            max_length=512,
            stride=128,
            truncation=True,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )
        for ids, mapping in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True):
            offsets = dict(buyer_tokens(mapping, intervals))
            label = training_label(offsets, answer) if training else None
            items.append(Window(row.chat_id, ids, {} if training else offsets, label))
    return items, texts


def collate(items, pad):
    tokens = [torch.tensor(w.ids) for w in items]
    ids = pad_sequence(tokens, batch_first=True, padding_value=pad)
    lengths = torch.tensor([len(t) for t in tokens])
    mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
    inputs = {"input_ids": ids, "attention_mask": mask.long()}
    if items[0].label is not None:
        inputs["start_positions"], inputs["end_positions"] = torch.tensor(
            [w.label for w in items]
        ).T
    return inputs


def best_span(window, text, starts, ends):
    positions = np.array(list(window.offsets), dtype=np.int64)

    def shortlist(logits):
        return positions[np.argsort(logits[positions])[-15:]]

    baseline = float(starts[0] + ends[0])
    best = Candidate()
    for i, j in product(shortlist(starts), shortlist(ends)):
        if not 0 <= j - i <= 12:
            continue
        first, lo, _ = window.offsets[i]
        last, _, hi = window.offsets[j]
        if first != last or not 0 < hi - lo <= 30:
            continue
        score = float(starts[i] + ends[j]) - baseline
        if score > best.score:
            span = text[lo:hi].strip()
            while span.endswith("?"):
                span = span[:-1].strip()
            if span:
                best = Candidate(score, span)
    return best


@torch.no_grad()
def predict(model, data, pad):
    items, texts = data
    model.eval()
    loader = DataLoader(items, batch_size=32, shuffle=False, collate_fn=partial(collate, pad=pad))
    results = {key: Candidate() for key in texts}
    offset = 0
    for batch in tqdm(loader, desc="Extracting prices"):
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            output = model(**{name: tensor.to(DEVICE) for name, tensor in batch.items()})
        starts = output.start_logits.float().cpu().numpy()
        ends = output.end_logits.float().cpu().numpy()
        for start, end in zip(starts, ends, strict=True):
            item = items[offset]
            offset += 1
            candidate = best_span(item, texts[item.key], start, end)
            if candidate.score > results[item.key].score:
                results[item.key] = candidate
    return results
