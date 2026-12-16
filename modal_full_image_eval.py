"""Evaluate our trained DehazeXL on whole images from the held-out mini split."""

import json
from itertools import product
from math import log10
from pathlib import Path
from statistics import mean
from time import perf_counter

import modal

from mini_train_data import SOURCE
from modal_train import (
    LEARNING_RATE, RUN, SEED, TILE_ROOT, build_training_model, data_cache,
    ssim_map, training_image, training_volume,
)

app = modal.App("dehazexl-8k-checkpoint-eval")
SIDE = 8192
PAPER = {"psnr": 32.35, "ssim": 0.9863}
MODEL = "dehazexl-upstream"


def full_image_metrics(prediction, target, rows=128):
    import torch

    height, width = prediction.shape[-2:]
    squared_error = torch.zeros((), device=prediction.device, dtype=torch.float64)
    ssim_total = torch.zeros_like(squared_error)
    for start in range(0, height, rows):
        end = min(start + rows, height)
        x, y = prediction[..., start:end, :], target[..., start:end, :]
        squared_error += (x - y).square().sum(dtype=torch.float64)
    # A six-row overlap preserves every interior 7x7 SSIM window across stripes.
    for start in range(0, height - 6, rows):
        end = min(start + rows, height - 6) + 6
        x, y = prediction[..., start:end, :], target[..., start:end, :]
        ssim_total += ssim_map(x, y).sum(dtype=torch.float64)
    mse = squared_error.item() / prediction.numel()
    return {
        "psnr": -10 * log10(max(mse, torch.finfo(torch.float64).tiny)),
        "ssim": ssim_total.item() / (prediction.shape[1] * (height - 6) * (width - 6)),
    }


@app.function(
    image=training_image.add_local_python_source("modal_train"),
    gpu="A100-80GB",
    cpu=2,
    memory=8192,
    timeout=480,
    scaledown_window=2,
    max_containers=1,
    volumes={
        "/cache": data_cache.with_mount_options(read_only=True),
        "/runs": training_volume.with_mount_options(read_only=True),
    },
)
def evaluate_full(epoch: int):
    import numpy as np
    import torch
    from PIL import Image

    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads((TILE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    path = Path("/runs") / RUN / MODEL / f"epoch-{epoch:02}.pth"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint["settings"]["manifest"] != manifest or checkpoint["history"][-1]["epoch"] != epoch:
        raise ValueError("Checkpoint does not match the requested epoch and split")
    model, _, _, architecture = build_training_model(MODEL, LEARNING_RATE)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.eval()

    def image_tensor(folder, scene):
        with Image.open(SOURCE / folder / f"{scene}.png") as source:
            if source.size != (SIDE, SIDE):
                raise ValueError(f"Unexpected dimensions for {folder}/{scene}: {source.size}")
            array = np.array(source.convert("RGB"))
        return torch.from_numpy(array).to("cuda", dtype=torch.float32).div_(255).permute(2, 0, 1)[None]

    for scene, level in product(manifest["scenes"]["test"], manifest["levels"]):
        hazy = image_tensor(level, scene)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        forward_started = perf_counter()
        print(f"Running full 8192 x 8192 forward pass for {scene}/{level}", flush=True)
        with torch.inference_mode():
            prediction = model(hazy)
            torch.cuda.synchronize()
            forward_seconds = perf_counter() - forward_started
            del hazy
            if prediction.shape != (1, 3, SIDE, SIDE) or not prediction.isfinite().all():
                raise ValueError(f"Invalid full-resolution prediction for {scene}/{level}")
            prediction.clamp_(0, 1).mul_(255).round_().div_(255)
            clear = image_tensor("clear", scene)
            scores = full_image_metrics(prediction, clear)
            del prediction, clear
        yield {
            "scene": scene,
            "haze_level": level,
            "width": SIDE,
            "height": SIDE,
            **scores,
            "forward_seconds": forward_seconds,
            "worker_seconds": perf_counter() - started,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "gpu": torch.cuda.get_device_name(),
            "architecture": architecture,
        }


@app.local_entrypoint()
def main(epoch: int = 15):
    destination = Path("artifacts") / RUN / f"dehazexl-epoch{epoch:02}-test-8k.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in evaluate_full.remote_gen(epoch):
        rows.append(row)
        print(json.dumps(row), flush=True)
        summary = {key: mean(item[key] for item in rows) for key in PAPER}
        report = {
            "checkpoint": f"epoch-{epoch:02}.pth",
            "dataset": "8KDehaze mini, scene-disjoint test split",
            "precision": "FP32, TF32 disabled",
            "inference": "One full-resolution forward pass per hazy image",
            "metrics": "Mean of per-image PSNR and SSIM, rounded uint8 RGB, 7x7 SSIM window",
            "complete": len(rows) == 12,
            "mean": summary,
            "paper_table_2_8kdehaze": PAPER,
            "delta_from_paper": {key: summary[key] - PAPER[key] for key in PAPER},
            "images": rows,
        }
        destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if len(rows) != 12:
        raise RuntimeError(f"Expected 12 full-resolution pairs, received {len(rows)}")
    print(destination.resolve())
