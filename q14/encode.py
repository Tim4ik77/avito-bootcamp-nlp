import gzip
import hashlib
import json
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

HERE = Path(os.environ["PRICE_WORK"])
CFG = json.loads((Path(__file__).with_name("config.json")).read_text(encoding="utf-8"))
SRC = Path(
    snapshot_download(
        CFG["model"],
        revision=CFG["model_revision"],
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model"],
    )
)
DATA_SHA = "c242dd8b6f1eac6be2055a4e45167fd66019611afe6f76d681ff2d7a53e261c6"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def prompt(tok, v, ms):
    body = "\n".join(("С: " if m["side"] else "П: ") + m["text"] for m in ms)
    s = tok.apply_chat_template(
        [
            dict(role="system", content=CFG["system_prompt"]),
            dict(role="user", content=CFG["user_template"].format(vertical=v, messages=body)),
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert s.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return tok.encode(s, add_special_tokens=False)


if __name__ == "__main__":
    assert (
        sha(
            (
                "SYSTEM\n" + CFG["system_prompt"] + "\n\nUSER\n" + CFG["user_template"] + "\n"
            ).encode()
        )
        == CFG["prompt_sha256"]
    )
    for k, d in CFG["model_file_sha256"].items():
        assert sha((SRC / k).read_bytes()) == d, k
    for k, n in CFG["model_shard_sizes"].items():
        assert (SRC / k).stat().st_size == n, k
    raw = gzip.decompress((HERE / "train.json.gz").read_bytes())
    assert sha(raw) == DATA_SHA
    tok = AutoTokenizer.from_pretrained(SRC)
    assert tok.eos_token_id == 151645 and tok.pad_token_id == 151643
    ex = []
    for v, ms, answer in json.loads(raw):
        p = prompt(tok, v, ms)
        y = tok.encode(answer, add_special_tokens=False)
        assert tok.decode(y, clean_up_tokenization_spaces=False) == answer
        ex.append((p, y + [tok.eos_token_id]))
    lengths = [len(x) + len(y) for x, y in ex]
    print(
        "examples",
        len(ex),
        "tokens",
        sum(lengths),
        "median",
        sorted(lengths)[len(ex) // 2],
        "max",
        max(lengths),
        "over 2048",
        sum(x > 2048 for x in lengths),
    )
    assert len(ex) == 23451 and max(lengths) < 16384
    torch.save((DATA_SHA, CFG["prompt_sha256"], ex), HERE / "tokens.tmp")
    os.replace(HERE / "tokens.tmp", HERE / "tokens.pt")
