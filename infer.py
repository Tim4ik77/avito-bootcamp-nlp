"""Build answer.csv from four saved predictions, or run models with --run-models."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from runner import MODELS, run
from ensemble import combine, write_predictions

REFERENCE = Path(__file__).resolve().parent / "reference"


def read_test(test):
    with test.open(encoding="utf-8-sig", newline="") as f:
        rows = {}
        for r in csv.DictReader(f, strict=True):
            k = r["chat_id"]
            if not k or k in rows:
                raise ValueError(f"Duplicate or missing ID {k!r}")
            rows[k] = (r["vertical"], json.loads(r["payload"]))
    if not rows:
        raise ValueError("Empty test file")
    return rows


def clean_test(rows, dest):
    from prepare import clean

    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "vertical", "payload"])
        for k, (v, msgs) in rows.items():
            w.writerow([k, v, json.dumps(clean(msgs), separators=(",", ":"), ensure_ascii=False)])


def normalize(raw, rows):
    if raw.keys() != rows.keys():
        raise ValueError("Predictions do not match test IDs")
    out = {}
    for k, (_, msgs) in rows.items():
        p = raw[k]
        ok = p and p == p.strip() and any(not m["side"] and p in m["text"] for m in msgs)
        out[k] = p if ok else "NONE"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", nargs="?", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--run-models", action="store_true", help="Generate new predictions on GPU")
    parser.add_argument("--test", type=Path, help="Test CSV for model inference (data/test.csv)")
    parser.add_argument("--work", type=Path, help="Model weights directory (weights/)")
    parser.add_argument("--pred-dir", type=Path,
                        help="CSV input (reference/) or model output (predictions/)")
    parser.add_argument("--out", type=Path, default=Path("answer.csv"))
    parser.add_argument("--plan", action="store_true", help="Show the plan without writing files")
    a = parser.parse_args()
    if a.out.resolve().is_relative_to(REFERENCE):
        parser.error("Choose --out outside reference/ to preserve the saved results.")
    if not a.run_models:
        if a.model != "all" or a.test or a.work:
            parser.error("Selecting a model, --test or --work requires --run-models.")
        folder = a.pred_dir or REFERENCE
        if a.plan:
            print(f"Combine {', '.join(m + '.csv' for m in MODELS)} from {folder} into {a.out}")
            return
        missing = [m + ".csv" for m in MODELS if not (folder / (m + ".csv")).is_file()]
        if missing:
            parser.error(f"Missing files in {folder}: {', '.join(missing)}")
        combine(folder, a.out)
        return

    a.pred_dir = a.pred_dir or Path("predictions")
    if a.pred_dir.resolve().is_relative_to(REFERENCE):
        parser.error("Choose --pred-dir outside reference/ for new predictions.")
    a.work = a.work or Path("weights")
    models = MODELS if a.model == "all" else [a.model]
    test = (a.test or Path("data/test.csv")).resolve()
    if not a.plan:
        rows = read_test(test)
    with TemporaryDirectory() as temp:
        clean = Path(temp) / "clean.csv"
        if not a.plan and set(models) & {"q9", "q14"}:
            clean_test(rows, clean)
        for name in models:
            raw = Path(temp) / (name + ".csv")
            env = {"PRICE_OUT": raw, "PRICE_TEST": test, "PRICE_CLEAN": clean}
            run(name, "infer.py", a.work.resolve() / name, env, plan=a.plan)
            if a.plan:
                continue
            with raw.open(encoding="utf-8-sig", newline="") as f:
                items = list(csv.DictReader(f, strict=True))
            data = {r["chat_id"]: r["target_price"] for r in items}
            if len(items) != len(data):
                raise ValueError("Duplicate ID in model output")
            write_predictions(a.pred_dir / raw.name, normalize(data, rows))
    if a.model == "all" and not a.plan:
        combine(a.pred_dir, a.out)


if __name__ == "__main__":
    main()
