import csv
import hashlib
import json
import re
import gzip
from collections import defaultdict
from pathlib import Path


NOISE = re.compile(
    r"<[A-Z_]+(?:-#\d+)?>|\\u[dD][89aAbB][0-9A-Fa-f]{2}\\u[dD][c-fC-F][0-9A-Fa-f]{2}"
    r"|[\U0001F300-\U0001FAFF\uFE0F\u200D]"
)
GREETING = re.compile(
    r"(здравствуйте|здравствуй|привет|доброе утро|добрый (день|вечер)|спасибо)[\s!.,)🙂]*", re.I
)


def clean(turns):
    kept = []
    for m in turns:
        s = NOISE.sub(" ", m["text"]).strip()
        if not s or GREETING.fullmatch(s):
            continue
        entry = {"side": m["side"], "text": s}
        if not kept or kept[-1] != entry:
            kept.append(entry)
    return kept


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def write_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(data, work):
    from sklearn.model_selection import StratifiedGroupKFold

    out = work / "q9" / "data"
    out.mkdir(exist_ok=True, parents=True)
    splits = {}
    audit = []
    counts = {}
    for split in ("val", "test", "train"):
        source = read_csv(data / f"{split}.csv")
        rs = []
        for r in source:
            ms = json.loads(r["payload"])
            assert all(type(m["side"]) is bool and isinstance(m["text"], str) for m in ms)
            turns = clean(ms)
            normalized = [(m["side"], " ".join(m["text"].casefold().split())) for m in turns]
            group = hashlib.sha256(json.dumps(normalized, ensure_ascii=False).encode()).hexdigest()
            payload = json.dumps(turns, ensure_ascii=False, separators=(",", ":"))
            rs.append(dict(r, payload=payload, group=group))
            if ms != turns:
                audit.append((split, r["chat_id"], "text_cleaned"))
        held = {r["group"] for s in ("test", "val") for r in splits.get(s, [])}
        held_ids = {r["chat_id"] for s in ("test", "val") for r in splits.get(s, [])}
        id_content = defaultdict(set)
        group_labels = defaultdict(set)
        for r in rs:
            id_content[r["chat_id"]].add((r["group"], r.get("target"), r["vertical"]))
            group_labels[r["group"]].add(r.get("target"))
        seen = set()
        kept = []
        for r in rs:
            group = r["group"]
            reasons = []
            turns = json.loads(r["payload"])
            if not turns:
                reasons.append("empty_after_clean")
            if len(id_content[r["chat_id"]]) > 1:
                reasons.append("conflicting_id")
            if len(group_labels[group]) > 1:
                reasons.append("conflicting_text_label")
            if group in held or r["chat_id"] in held_ids:
                reasons.append("heldout_overlap")
            if (group, r["vertical"]) in seen:
                reasons.append("duplicate")
            if r.get("target", "NONE") != "NONE" and not any(
                not m["side"] and r["target"] in m["text"] for m in turns
            ):
                reasons.append("no_exact_buyer_span")
            audit.extend((split, r["chat_id"], reason) for reason in reasons)
            if split != "train" or not reasons:
                kept.append(r)
                seen.add((group, r["vertical"]))
        splits[split] = kept
        counts[split] = {"input": len(rs), "output": len(kept)}
    train = splits["train"]
    strata = [r["vertical"] + str(r["target"] != "NONE") for r in train]
    for fold, (_, ix) in enumerate(
        StratifiedGroupKFold(5, shuffle=True, random_state=231).split(
            strata, strata, [r["group"] for r in train]
        )
    ):
        for i in ix:
            train[i]["fold"] = fold
    for split, rows in splits.items():
        write_rows(out / f"{split}.csv", list(rows[0]), rows)
    with (out / "audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "chat_id", "event"])
        w.writerows(audit)
    (out / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(counts)

    held = {r["group"] for r in splits["test"]}
    ids = {r["chat_id"] for r in splits["test"]}
    extra = [r for r in splits["val"] if r["group"] not in held and r["chat_id"] not in ids]
    if (len(train), len(extra)) != (19831, 3620):
        raise ValueError("Expected the original contest train, val and test files")
    payload = [[r["vertical"], json.loads(r["payload"]), r["target"]] for r in train + extra]
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    if (
        hashlib.sha256(blob).hexdigest()
        != "c242dd8b6f1eac6be2055a4e45167fd66019611afe6f76d681ff2d7a53e261c6"
    ):
        raise ValueError("Unexpected cleaned train + val content or order")
    q14 = work / "q14"
    q14.mkdir(parents=True, exist_ok=True)
    (q14 / "train.json.gz").write_bytes(gzip.compress(blob, compresslevel=4, mtime=0))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    prepare(args.data.resolve(), args.work.resolve())
