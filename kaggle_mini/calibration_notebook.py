"""Generate one private Kaggle experiment per frozen backbone."""
import argparse
import json
from pathlib import Path

from notebook import ROOT

parser = argparse.ArgumentParser()
parser.add_argument("--epoch", type=int, choices=[5, 20], required=True)
parser.add_argument("--seconds", type=int, required=True)
parser.add_argument("--windows", action="store_true")
args = parser.parse_args()
out = ROOT / "artifacts" / f"calibrate-{args.epoch}"
out.mkdir(parents=True, exist_ok=True)
title = f"DehazeXL Calibration Epoch {args.epoch}"
if args.windows:
    title = "DehazeXL Boundary Fusion"
    out = ROOT / "artifacts" / "boundary-fusion"
    out.mkdir(exist_ok=True)
slug = title.lower().replace(" ", "-")
part = 1 if args.epoch == 5 else 2
meta = dict(id=f"louaizahran/{slug}", title=title, code_file="experiment.ipynb", language="python",
            kernel_type="notebook", is_private=True, enable_gpu=True, enable_internet=True,
            dataset_sources=[], competition_sources=[], model_sources=[],
            kernel_sources=[f"louaizahran/dehazexl-mini-train-50-part-{part}"])
if args.windows:
    meta["kernel_sources"] = [f"louaizahran/dehazexl-mini-train-50-part-{i}" for i in (1, 2)]
cells = []


def cell(code):
    cells.append(dict(cell_type="code", metadata={}, source=code.splitlines(keepends=True),
                      execution_count=None, outputs=[]))


cell("%pip install -q timm==1.0.15 einops==0.8.1 tensorboard")
for source in ("mini_dataset.py", "xl_trials.py", "kaggle_mini/images.py", "kaggle_xl/network.py",
               "kaggle_xl/parallel.py", "kaggle_mini/train.py", "kaggle_mini/calibrate.py", "kaggle_mini/windows.py"):
    path = ROOT / source
    cell(f"%%writefile /kaggle/working/{path.name}\n" + path.read_text(encoding="utf8"))
cell(f"""import subprocess, sys
subprocess.run([sys.executable, '-u', 'calibrate.py', '--seconds', '{args.seconds}', '--epoch', '{args.epoch}'], check=True)
""")
if args.windows:
    cells.pop()
    cell(f"""import subprocess, sys
subprocess.run([sys.executable, '-u', 'windows.py', '--seconds', '{args.seconds}'], check=True)
""")
nb = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python",
          "name": "python3"}}, nbformat=4, nbformat_minor=4)
(out / "experiment.ipynb").write_text(json.dumps(nb), encoding="utf8")
(out / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf8")
