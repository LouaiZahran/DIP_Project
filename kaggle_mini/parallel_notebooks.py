"""Build independent private notebooks for one Kaggle workspace."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--owner",default="louaizahran")
parser.add_argument("--check",action="store_true",help="Validate all model and data inputs on CPU")
args=parser.parse_args()
kind="check" if args.check else "run"
for task in ("resume","physics","fusion","transfer"):
    slug=f"dehazexl-{task}-{kind}"
    dest=ROOT/"artifacts"/"parallel"/kind/task
    dest.mkdir(parents=True,exist_ok=True)
    meta=dict(id=f"{args.owner}/{slug}",title=slug.replace("-"," ").title(),code_file="run.ipynb",
              language="python",kernel_type="notebook",is_private=True,enable_gpu=not args.check,
              enable_internet=True,competition_sources=[],model_sources=[],
              kernel_sources=[f"{args.owner}/dehazexl-mini-train-50-part-2"],
              dataset_sources=["philiphofmann/o-haze"] if task=="transfer" else [])
    def cell(s):
        return dict(cell_type="code",source=s.splitlines(True),metadata={},outputs=[],execution_count=None)
    cells=[cell("%pip install -q timm==1.0.15 einops==0.8.1 tensorboard")]
    for file in ("mini_dataset.py","xl_trials.py","kaggle_xl/network.py","kaggle_xl/parallel.py",
                 "kaggle_mini/images.py","kaggle_mini/train.py","kaggle_mini/calibrate.py",
                 "kaggle_mini/windows.py","kaggle_mini/parallel_experiments.py"):
        path=ROOT/file
        cells.append(cell(f"%%writefile {path.name}\n"+path.read_text(encoding="utf8")))
    command=["-u","parallel_experiments.py",task]
    if args.check:
        command.append("--check")
    cells.append(cell(f"import sys, subprocess\nsubprocess.run([sys.executable]+{command!r},check=True)"))
    notebook=dict(cells=cells,nbformat=4,nbformat_minor=4,
                  metadata=dict(kernelspec=dict(name="python3",language="python",display_name="Python 3")))
    (dest/"kernel-metadata.json").write_text(json.dumps(meta))
    (dest/"run.ipynb").write_text(json.dumps(notebook))
