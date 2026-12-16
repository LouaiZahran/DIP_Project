"""Generate the private, bounded Kaggle mini training notebook."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", help="Previous run owner/slug")
    parser.add_argument("--part", type=int, default=1)
    args = parser.parse_args()

    def cell(text):
        return dict(cell_type="code", metadata={}, source=text.splitlines(keepends=True),
                    execution_count=None, outputs=[])

    cells = [cell("%pip install -q timm==1.0.15 einops==0.8.1 tensorboard\n")]
    for name, source in (("mini_dataset.py", "mini_dataset.py"),
                         ("images.py", "kaggle_mini/images.py"),
                         ("network.py", "kaggle_xl/network.py"),
                         ("parallel.py", "kaggle_xl/parallel.py"),
                         ("train.py", "kaggle_mini/train.py")):
        cells.append(cell(f"%%writefile /kaggle/working/{name}\n" +
                          (ROOT / source).read_text(encoding="utf8")))
    code = """import subprocess, sys
from pathlib import Path
cmd=[sys.executable,'-u','/kaggle/working/train.py',
     '--epochs','50','--batch','4','--microbatch','2','--minutes','600']
"""
    if args.resume:
        code += """matches=list(Path('/kaggle/input').rglob('mini-run/latest.pt'))
if len(matches)!=1:
    raise RuntimeError(f'Expected one previous training output, found {len(matches)}')
cmd.extend(['--resume',str(matches[0].parent)])
"""
    code += "subprocess.run(cmd,check=True)\n"
    cells.append(cell(code))
    notebook = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3",
                    "language": "python", "name": "python3"}}, nbformat=4, nbformat_minor=4)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "train.ipynb").write_text(json.dumps(notebook), encoding="utf8")
    title = f"DehazeXL Mini Train 50 Part {args.part}"
    slug = title.lower().replace(" ", "-")
    meta = dict(id=f"{args.owner}/{slug}", title=title, code_file="train.ipynb", language="python",
                kernel_type="notebook", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[], competition_sources=[],
                kernel_sources=[args.resume] if args.resume else [],
                model_sources=[])
    (args.output / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf8")


if __name__ == "__main__":
    main()
