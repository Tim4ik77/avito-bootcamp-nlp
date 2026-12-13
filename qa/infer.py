"""Run the saved ruRoberta checkpoint and apply validation thresholds."""

from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from pipeline import DEVICE, predict, windows
from price_runtime import export, read_data, seed, work


def infer():
    seed()
    tokenizer = AutoTokenizer.from_pretrained(work(), use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(work()).to(DEVICE)
    rows = read_data("test")
    candidates = predict(model, windows(rows, tokenizer), tokenizer.pad_token_id)
    export(rows, candidates)


if __name__ == "__main__":
    infer()
