"""Score paired DehazeXL images on Modal."""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
CHECKPOINT = "https://github.com/fengyanzi/DehazingAttributionMap/releases/download/weight/weightforDAMtest.pth"
BENCHMARK = {"psnr": 32.35, "ssim": 0.9863}
MINI_ROOT = Path("/cache/8kdehaze-mini")

app = modal.App("dehazexl-eval")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("timm==1.0.15", "einops==0.8.1", "pillow==11.1.0", "scikit-image==0.25.2", "numpy==2.2.4")
    .add_local_dir(ROOT / "model", remote_path="/root/model", ignore=["**/__pycache__/**", "weights/**"])
    .add_local_dir(ROOT / "data" / "dehaze", remote_path="/root/demo")
)
cache = modal.Volume.from_name("dehazexl-eval-cache", create_if_missing=True)


@app.function(
    image=modal.Image.debian_slim(python_version="3.11").add_local_python_source("mini_dataset"),
    volumes={"/cache": cache},
    timeout=1200,
)
def prepare_mini(limit: int, seed: int) -> dict:
    from mini_dataset import REVISION, stage_pairs

    pairs = stage_pairs(MINI_ROOT / REVISION, limit, seed)
    cache.commit()
    return {"revision": REVISION, "pairs": pairs}


@app.function(image=image, gpu="A100-80GB", volumes={"/cache": cache}, timeout=1800, memory=16384)
def evaluate(dataset: str, seed: int, mini: dict | None) -> dict:
    import hashlib
    import math
    import os
    import shutil
    import tempfile
    import time
    from statistics import mean
    from urllib.request import urlopen

    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from torchvision.transforms.functional import to_tensor

    from model.dehaze_backbones.xt.decoders.decoder_pre import xT

    checkpoint = Path("/cache/weightforDAMtest.pth")
    if not checkpoint.exists():
        with tempfile.NamedTemporaryFile(dir=checkpoint.parent, delete=False) as download:
            temporary = Path(download.name)
            try:
                with urlopen(CHECKPOINT, timeout=120) as response:
                    shutil.copyfileobj(response, download)
                download.flush()
                if temporary.stat().st_size != 503_708_302:
                    raise ValueError("Unexpected checkpoint size")
                os.replace(temporary, checkpoint)
            finally:
                temporary.unlink(missing_ok=True)
        cache.commit()
    with checkpoint.open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()

    torch.manual_seed(seed)
    patch_batch_size = 16
    model = xT(patch_batch_size=patch_batch_size).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.cuda()

    if mini is None:
        root = Path("/root/demo")
        pairs = [("test1.png", "clear1.png")]
    else:
        root = MINI_ROOT / mini["revision"]
        pairs = mini["pairs"]
    rows = []
    for i, (hazy_path, clear_path) in enumerate(pairs):
        with Image.open(root / hazy_path) as source:
            hazy = source.convert("RGB")
        with Image.open(root / clear_path) as source:
            clear = source.convert("RGB")
        width, height = hazy.size
        if hazy.size != clear.size or width != height or width < 256 or width % 256:
            raise ValueError(f"Expected a matched square pair with dimensions divisible by 256: {hazy_path}")
        torch.manual_seed(seed + i)
        input_tensor = to_tensor(hazy).unsqueeze(0).cuda()
        torch.cuda.synchronize()
        print(f"Scoring {hazy_path} at {width} x {height}", flush=True)
        start = time.perf_counter()
        with torch.inference_mode():
            prediction = model(input_tensor)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            del input_tensor
            if not prediction.isfinite().all():
                raise ValueError(f"Nonfinite prediction: {hazy_path}")
            output = (
                prediction[0].clamp_(0, 1).mul_(255).to(torch.uint8)
                .permute(1, 2, 0).cpu().numpy()
            )
            del prediction
        target = np.asarray(clear)
        psnr = peak_signal_noise_ratio(target, output, data_range=255)
        row = {
            "hazy": hazy_path,
            "clear": clear_path,
            "size": [width, height],
            "psnr": float(psnr) if math.isfinite(psnr) else "Infinity",
            "ssim": float(structural_similarity(target, output, data_range=255, channel_axis=-1)),
            "seconds": seconds,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    averages = {metric: mean(float(row[metric]) for row in rows) for metric in BENCHMARK}
    delta = {metric: averages[metric] - BENCHMARK[metric] for metric in BENCHMARK}
    for values in (averages, delta):
        if not math.isfinite(values["psnr"]):
            values["psnr"] = "Infinity"
    return {
        "dataset": dataset,
        "dataset_revision": mini["revision"] if mini else None,
        "checkpoint": CHECKPOINT,
        "checkpoint_sha256": digest,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(),
        "precision": "fp32",
        "patch_batch_size": patch_batch_size,
        "metrics": "skimage, uint8 RGB, default SSIM window, mean across images",
        "paper_table_2_8kdehaze": BENCHMARK,
        "mean": averages,
        "delta_from_paper": delta,
        "pairs": rows,
    }


@app.local_entrypoint()
def main(dataset: str = "mini", limit: int = 4, seed: int = 22, output: str = ""):
    if dataset not in {"demo", "mini"}:
        raise ValueError("dataset must be demo or mini")
    mini = prepare_mini.remote(limit, seed) if dataset == "mini" else None
    result = evaluate.remote(dataset, seed, mini)
    path = Path(output or f"artifacts/{dataset}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, allow_nan=False)
    path.write_text(report + "\n", encoding="utf-8")
    print(report)
