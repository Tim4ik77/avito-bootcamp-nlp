"""Tokenization, NF4 backbone and two-pass decoding for Qwen2.5."""

import json
import math
from dataclasses import dataclass

import numpy as np
import torch
from huggingface_hub import snapshot_download
from peft import prepare_model_for_kbit_training
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from price_runtime import Candidate

SYSTEM_PROMPT = (
    "Найди в диалоге Авито наибольшую сумму, которую покупатель сам предложил "
    "или согласился заплатить за товар или услугу. Для диапазона возьми верхнюю границу. "
    "Не учитывай суммы, названные только продавцом, скидки, доставку и доплаты. "
    "Скопируй цену дословно из реплики покупателя без слов «за», «до», «максимум» "
    "и без вопросительного знака. Если покупатель не указал цену, ответь ровно NONE."
)


def checkpoint():
    return snapshot_download(
        "Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model"],
    )


def tokenizer_for(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def backbone(path):
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        path, quantization_config=quant, device_map={"": 0}, torch_dtype=torch.float16
    )
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)


@dataclass
class Request:
    key: str
    ids: list[int]
    buyer: list[str]


def encode(row, tokenizer, system_prompt=SYSTEM_PROMPT):
    messages = json.loads(row.payload)
    buyer = [m["text"] for m in messages if not m["side"]]
    dialog = "\n".join(
        ("Продавец: " if m["side"] else "Покупатель: ") + m["text"] for m in messages
    )
    if len(dialog) > 2400:
        dialog = dialog[:400] + "\n...\n" + dialog[-1995:]
    chat = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Категория: {row.vertical}\nДиалог:\n{dialog}"},
    ]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(text, add_special_tokens=False)
    # Reserve 32 out of 640 tokens for the answer.
    if len(ids) > 608:
        ids = ids[:160] + ids[-448:]
    return Request(row.chat_id, ids, buyer)


def restore_case(answer, buyer):
    text = answer.strip().strip('"').strip("'").strip()
    while text.endswith("?"):
        text = text[:-1].strip()
    if not text or text.upper() == "NONE":
        return "NONE"
    if not any(text in line for line in buyer):
        for line in buyer:
            pos = line.lower().find(text.lower())
            if pos >= 0:
                return line[pos : pos + len(text)]
    return text


def decode(model, tokenizer, requests, forbidden=None):
    """Reuse the same left padding and decoding settings for both passes."""
    size = 8
    first = forbidden is None
    for start in tqdm(range(0, len(requests), size), desc="Greedy" if first else "Retry"):
        batch = requests[start : start + size]
        tokens = [torch.tensor(item.ids) for item in batch]

        def left_pad(values, pad):
            return pad_sequence(
                values, batch_first=True, padding_value=pad, padding_side="left"
            ).cuda()

        ids = left_pad(tokens, tokenizer.pad_token_id)
        mask = left_pad([torch.ones_like(x) for x in tokens], 0)
        with torch.autocast("cuda", dtype=torch.float16):
            generated = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=20,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=first,
                bad_words_ids=forbidden,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        probs = [None] * len(batch)
        if first:
            none_token = tokenizer.encode("NONE", add_special_tokens=False)[0]
            probs = generated.scores[0].float().softmax(-1)[:, none_token].cpu().numpy()
        answers = generated.sequences[:, ids.shape[1] :].cpu()
        del generated
        for item, seq, p in zip(batch, answers, probs, strict=True):
            text = tokenizer.decode(seq, skip_special_tokens=True)
            yield item, restore_case(text, item.buyer), p


@torch.no_grad()
def predict(model, tokenizer, rows, system_prompt=SYSTEM_PROMPT):
    model.eval()
    model.config.use_cache = True
    cfg = model.generation_config
    cfg.do_sample = False
    cfg.temperature = cfg.top_p = cfg.top_k = None
    requests = [encode(row, tokenizer, system_prompt) for row in rows.itertuples(index=False)]
    requests.sort(key=lambda item: len(item.ids), reverse=True)
    results, retry = {}, []
    for item, span, prob in decode(model, tokenizer, requests):
        p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
        results[item.key] = Candidate(math.log((1 - p) / p), span)
        if span == "NONE" and p < 0.92:
            retry.append(item)
    if retry:
        forbidden = []
        for word in ("NONE", "none"):
            ids = tokenizer.encode(word, add_special_tokens=False)
            if ids and ids not in forbidden:
                forbidden.append(ids)
        # Keep the confidence from the unrestricted pass.
        for item, span, _ in decode(model, tokenizer, retry, forbidden):
            results[item.key] = Candidate(results[item.key].score, span)
    return results
