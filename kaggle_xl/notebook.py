"""Build a self-contained Kaggle notebook from the adjacent Python files."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cells = []


def cell(source, kind="code"):
    item = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        item.update(outputs=[], execution_count=None)
    cells.append(item)


cell("""# DehazeXL on Kaggle
Enable Internet and a GPU. Set the remaining minutes to the smaller of your session time and
GPU quota. The runner reserves 30 minutes for shutdown and saving. Run one mode per session.

For interruption recovery, create a dedicated private Hugging Face dataset, add a Kaggle
secret named `HF_TOKEN` with write access, and set BACKUP below. Each backup includes model,
Adam state, scheduler, RNG, split and TensorBoard logs. Without a backup, a lost session can
lose all progress since the previous saved notebook output. Use Save & Run All and attach
its output to the next session as PREVIOUS. Set FIRST_RUN only when starting from scratch.
""", "markdown")
cell('''import time
started = time.monotonic()
MODE = "train"  # train, 8k, 4kid or ohaze
MINUTES_LEFT = 660  # edit before every session
FIRST_RUN = False  # True on the first training session only
BACKUP = ""  # e.g. "your-hf-name/dehazexl-private"
PREVIOUS = ""  # "auto" finds one mounted training output, or specify its directory
ROOT = ""  # blank for streaming 8KDehaze, required for 4kid and ohaze
PAPER_COUNT = True  # 9000 training pairs and four separate validation scenes
SCHEDULE_EPOCHS = 500
BATCH = 14  # global batch across two Tesla T4 GPUs
MAX_UPDATES = 0  # use 1 for a first-step test, 0 to run until the time reserve
''')
cell('''%pip install -q timm==1.0.15 einops==0.8.1 tensorboard scikit-image
from pathlib import Path
scripts = Path("/kaggle/working/xl_scripts")
scripts.mkdir(exist_ok=True)
''')
for name in ["data.py", "network.py", "parallel.py", "run.py"]:
    cell(f"%%writefile /kaggle/working/xl_scripts/{name}\n" + (ROOT / name).read_text(encoding="utf-8"))
cell('''import os
import subprocess
import sys

env = os.environ.copy()
remaining = MINUTES_LEFT - (time.monotonic() - started) / 60
cmd = [sys.executable, "-u", str(scripts / "run.py"), MODE,
       "--minutes", str(remaining), "--epochs", str(SCHEDULE_EPOCHS), "--steps", str(MAX_UPDATES),
       "--batch", str(BATCH)]
if FIRST_RUN:
    cmd.append("--fresh")
if PAPER_COUNT:
    cmd.append("--paper-count")
if ROOT:
    cmd.extend(["--root", ROOT])
if PREVIOUS:
    if PREVIOUS == "auto":
        matches = list(Path("/kaggle/input").rglob("dehazexl/latest.pt"))
        if len(matches) != 1:
            raise RuntimeError("Attach exactly one previous DehazeXL notebook output before resuming.")
        PREVIOUS = str(matches[0].parent)
    cmd.extend(["--resume", PREVIOUS])
if BACKUP:
    from kaggle_secrets import UserSecretsClient
    env["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    cmd.extend(["--backup", BACKUP])
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait():
        raise RuntimeError("DehazeXL failed. See the training output above.")
''')
cell("""## Outputs
Save the entire `/kaggle/working/dehazexl` directory. Inspect `progress.json` and the last
successful backup message before starting another session. Evaluate one saved checkpoint
at a time. For 4KID Daytime and O-HAZE, set ROOT to a directory with paired `hazy/` and
`gt/` files. Score summaries include a completion flag and every tested pair.
""", "markdown")
notebook = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "nbformat": 4,
    "nbformat_minor": 4,
}
(ROOT / "DehazeXL.ipynb").write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
