"""Train one model or all four in sequence on the competition files."""

import argparse
from pathlib import Path
from runner import MODELS, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*MODELS, "all"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument(
        "--portable",
        action="store_true",
        help="Use native PEFT for the second Q9 stage instead of Unsloth LoRA_W.",
    )
    parser.add_argument(
        "--plan", action="store_true", help="List commands without training or loading data."
    )
    a = parser.parse_args()
    data, work = a.data.resolve(), a.work.resolve()
    models = MODELS if a.model == "all" else [a.model]
    if set(models) & {"q9", "q14"} and not a.plan:
        from prepare import prepare

        prepare(data, work)
    for name in models:
        dst = work / name
        env = {"PRICE_DATA": data, "PRICE_PORTABLE": int(a.portable)}

        def stage(script, *args):
            run(name, script, dst, env, args, plan=a.plan)

        if name == "q9":
            stage("train.py")
            stage("continue_val.py")
        elif name == "q14":
            stage("encode.py")
            stage("train.py")
        else:
            if not a.plan and (dst / "thresholds.json").exists():
                raise FileExistsError(
                    f"{dst} already contains a trained model. Use a new --work directory."
                )
            stage("train.py")


if __name__ == "__main__":
    main()
