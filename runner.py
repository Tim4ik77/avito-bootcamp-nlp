"""Launch each model in a fresh interpreter and release GPU memory on exit."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ("q9", "q14", "q7", "qa")


def run(name, script, work, extra, args=(), plan=False):
    executable = os.environ.get("PYTHON_" + name.upper(), sys.executable)
    env = dict(
        os.environ,
        PRICE_WORK=str(work.resolve()),
        PYTHONUTF8="1",
        TOKENIZERS_PARALLELISM="false",
        **{k: str(v) for k, v in extra.items()},
    )
    if name in ("q7", "qa"):
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("OMP_NUM_THREADS", "4")
    cmd = [executable, "-X", "utf8", "-u", str(ROOT / name / script), *args]
    print(">", subprocess.list2cmdline(cmd), flush=True)
    if not plan:
        work.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True, env=env, cwd=work)
