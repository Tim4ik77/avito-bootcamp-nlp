"""CPU-only audit of the archived votes. No external files or ML libraries needed."""

import hashlib
import json
import tempfile
from pathlib import Path
from ensemble import combine, choose, read_predictions, write_predictions
from infer import normalize
from runner import MODELS

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"


def main():
    report = json.loads((REF / "result.json").read_text(encoding="utf-8"))
    assert tuple(report["order"]) == MODELS
    assert choose(["NONE", "10", "10", "NONE"]) == ("NONE", True)
    assert choose(["7", "8", "9", "NONE"]) == ("7", True)
    assert choose(["10", "NONE", "NONE", "NONE"]) == ("NONE", False)
    assert choose(["1", "2", "3", "3"]) == ("3", False)
    test = {"0001": ("Goods", [{"side": True, "text": "12,5к"}, {"side": False, "text": "10к"}])}
    assert normalize({"0001": "12,5к"}, test) == {"0001": "NONE"}
    assert normalize({"0001": "10к"}, test) == {"0001": "10к"}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "answer.csv"
        write_predictions(path, {"007": "12,5к", "001": "NONE"})
        assert read_predictions(path)["007"] == "12,5к"
        for name, sha in report["input_sha256"].items():
            assert hashlib.sha256((REF / (name + ".csv")).read_bytes()).hexdigest() == sha
        actual = combine(REF, path)
        assert all(report[k] == v for k, v in actual.items())
        assert path.read_bytes() == (REF / "answer.csv").read_bytes()
    print("OK: output matches reference/answer.csv byte for byte.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
