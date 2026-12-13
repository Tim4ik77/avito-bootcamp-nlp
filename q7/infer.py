"""Predict with the trained Qwen2.5 adapter and its validation thresholds."""

from peft import PeftModel
from pipeline import SYSTEM_PROMPT, backbone, checkpoint, predict, tokenizer_for
from price_runtime import export, read_data, seed, work


def adapter_prompt(folder):
    """Keep the saved adapter and its training instruction together."""
    for name in ("system_prompt.txt", "training_prompt.txt"):
        path = folder / name
        if path.is_file():
            prompt = path.read_text(encoding="utf-8-sig").rstrip("\r\n")
            if not prompt.strip():
                raise ValueError(f"Empty instruction in {path}")
            print(f"Using training instruction from {name}", flush=True)
            return prompt
    print("No adapter instruction found. Using the training code default.", flush=True)
    return SYSTEM_PROMPT


def infer():
    seed()
    tokenizer = tokenizer_for(
        work() if (work() / "tokenizer_config.json").exists() else checkpoint()
    )
    model = PeftModel.from_pretrained(backbone(checkpoint()), work())
    rows = read_data("test")
    export(rows, predict(model, tokenizer, rows, adapter_prompt(work())))


if __name__ == "__main__":
    infer()
