"""One exact-string vote per model including NONE. No training dependencies."""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from runner import MODELS


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError(f"Bad header in {path}")
        out = {}
        for k, v in reader:
            if not k or k in out or not v or v != v.strip():
                raise ValueError(f"Invalid record in {path}, ID {k!r}")
            out[k] = v
    if not out:
        raise ValueError(f"Empty CSV {path}")
    return out


def write_predictions(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\r\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(items.items())
    if list(read_predictions(tmp).items()) != list(items.items()):
        raise RuntimeError("CSV verification failed")
    tmp.replace(path)


def choose(values):
    counts = Counter(values)
    top = max(counts.values())
    # Python preserves insertion order. First tied prediction wins.
    winners = [s for s, n in counts.items() if n == top]
    return winners[0], len(winners) > 1


def combine(folder, dest):
    files = [folder / (m + ".csv") for m in MODELS]
    if dest.resolve() in [p.resolve() for p in files]:
        raise ValueError("Refusing to overwrite an input")
    data = [read_predictions(p) for p in files]
    if any(d.keys() != data[0].keys() for d in data[1:]):
        raise ValueError("The four models must cover the same IDs")
    output = {}
    ties = 0
    for key in data[0]:
        output[key], tie = choose([d[key] for d in data])
        ties += tie
    write_predictions(dest, output)
    report = dict(
        rows=len(output),
        prices=sum(x != "NONE" for x in output.values()),
        ties=ties,
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
    )
    print(dest, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--out", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    combine(args.pred_dir, args.out)
