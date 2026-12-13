import json

SYSTEM = (
    "Извлеки последнюю сумму, которую инициатор переписки предлагает заплатить за товар, транспорт, "
    "объект недвижимости или услугу либо называет своим бюджетом. Ответ дословно из его реплики. "
    "Отличай цену от суммы скидки, отдельной доплаты, доставки, чужой цены, даты и количества."
)
RULES = {
    "plain": "Верни только исходный фрагмент или NONE.",
}
SPEAKERS = ("Инициатор: ", "Ответчик: ")


def example(row, method, tok, training):
    assert method == "plain"
    content = "\n".join(SPEAKERS[int(m["side"])] + m["text"] for m in json.loads(row["payload"]))
    instruction = SYSTEM + " " + RULES[method]
    chat = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": row["vertical"] + "\n" + content},
    ]
    prefix = tok.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
    )
    if not training:
        return prefix
    return prefix, tok.encode(row["target"], add_special_tokens=False) + [tok.eos_token_id]


def decode(row, method, answer):
    return answer or "NONE"
