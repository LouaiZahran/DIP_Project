"""Score paired DehazeXL images on Modal."""

import json
from pathlib import Path
from statistics import mean

import modal

ROOT = Path(__file__).resolve().parent
CHECKPOINT = "https://github.com/fengyanzi/DehazingAttributionMap/releases/download/weight/weightforDAMtest.pth"
V2_SPACE = "https://huggingface.co/spaces/fengyanzi/DehazeXLv2"
V2_CODE_REVISION = "a0b51c8386a7cb6359940f6cf190a08e9ab4d1c3"
V2_RELEASE = "https://huggingface.co/fengyanzi/Dehazexlv2/resolve/26439538fcdb61bd24add37836ce6c389dc4a43d"
V2_WEIGHTS = "dehazexlv2_RS_v0_0.pth"
V2_CONFIG = "dehazexlv2_default.yaml"
V2_SHA256 = "3916d91bffaef898d8334595e6508d5da02d152e8dac2d3920e32b9ee1bde562"
BENCHMARK = {"psnr": 32.35, "ssim": 0.9863}
MINI_ROOT = Path("/cache/8kdehaze-mini")

app = modal.App("dehazexl-eval")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("timm==1.0.15", "einops==0.8.1", "pillow==11.1.0", "scikit-image==0.25.2", "numpy==2.2.4")
    .apt_install("git")
    .run_commands(
        "git init /opt/dehazexlv2-space",
        f"git -C /opt/dehazexlv2-space fetch --depth 1 {V2_SPACE} {V2_CODE_REVISION}",
        "git -C /opt/dehazexlv2-space checkout FETCH_HEAD -- dehazexlv2",
    )
    .env({"PYTHONPATH": "/opt/dehazexlv2-space"})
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


@app.function(
    image=image, gpu="A100-80GB", volumes={"/cache": cache}, timeout=1800,
    memory=16384, max_containers=6, retries=1,
)
def evaluate(dataset: str, seed: int, mini: dict | None, variant: str, start_index: int = 0) -> dict:
    import hashlib
    import math
    import os
    import shutil
    import tempfile
    import time
    from urllib.request import urlopen

    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from torchvision.transforms.functional import to_tensor

    def stage(url: str, path: Path, size: int) -> str:
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as download:
                temporary = Path(download.name)
                try:
                    with urlopen(url, timeout=120) as response:
                        shutil.copyfileobj(response, download)
                    download.flush()
                    if temporary.stat().st_size != size:
                        raise ValueError(f"Unexpected file size for {path.name}")
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
            cache.commit()
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    torch.manual_seed(seed)
    if variant == "v2":
        from dehazexlv2 import DehazeXL

        checkpoint_url = f"{V2_RELEASE}/{V2_WEIGHTS}"
        checkpoint = Path("/cache") / V2_WEIGHTS
        digest = stage(checkpoint_url, checkpoint, 145_038_772)
        if digest != V2_SHA256:
            raise ValueError("Unexpected SHA-256 for DehazeXLv2 checkpoint")
        config_url = f"{V2_RELEASE}/{V2_CONFIG}"
        config = Path("/cache") / V2_CONFIG
        stage(config_url, config, 971)
        model = DehazeXL(checkpoint, config=config, device="cuda:0", download=False)
        settings = {
            "space_revision": V2_CODE_REVISION,
            "config": config_url,
            "parameters": sum(parameter.numel() for parameter in model._network.parameters()),
            "precision": "fp16 autocast",
            "patch_batch_size": model.tile_batch_size,
            "timing": "Space predictor, includes RGB conversion, streaming forward, and output conversion",
            "quantization": "round to nearest, Space default",
        }
    else:
        from model.dehaze_backbones.xt.decoders.decoder_pre import xT

        checkpoint_url = CHECKPOINT
        checkpoint = Path("/cache/weightforDAMtest.pth")
        digest = stage(checkpoint_url, checkpoint, 503_708_302)
        model = xT(patch_batch_size=16).eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.cuda()
        settings = {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "precision": "fp32",
            "patch_batch_size": 16,
            "timing": "GPU forward only",
            "quantization": "truncate, upstream DAM preview convention",
        }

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
        torch.manual_seed(seed + start_index + i)
        print(f"Scoring {hazy_path} at {width} x {height}", flush=True)
        if variant == "v2":
            restored = model(hazy, save=False)[0]
            output = np.asarray(restored.image)
            seconds = restored.elapsed
        else:
            input_tensor = to_tensor(hazy).unsqueeze(0).cuda()
            torch.cuda.synchronize()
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
        if output.shape != target.shape:
            raise ValueError(f"Restored image shape differs from reference: {hazy_path}")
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

    return {
        "dataset": dataset,
        "dataset_revision": mini["revision"] if mini else None,
        "model": variant,
        "checkpoint": checkpoint_url,
        "checkpoint_sha256": digest,
        "seed": seed,
        "gpu": torch.cuda.get_device_name(),
        **settings,
        "metrics": "skimage, uint8 RGB, default SSIM window, mean across images",
        "paper_table_2_8kdehaze": BENCHMARK,
        "pairs": rows,
    }


def summarize(reports: list[dict]) -> dict:
    import math

    rows = [row for report in reports for row in report["pairs"]]
    averages = {metric: mean(float(row[metric]) for row in rows) for metric in BENCHMARK}
    delta = {metric: averages[metric] - BENCHMARK[metric] for metric in BENCHMARK}
    for values in (averages, delta):
        if not math.isfinite(values["psnr"]):
            values["psnr"] = "Infinity"
    return {
        **reports[0],
        "gpu": ", ".join(sorted({report["gpu"] for report in reports})),
        "distinct_scenes": len({row["clear"] for row in rows}),
        "mean": averages,
        "mean_seconds": mean(row["seconds"] for row in rows),
        "delta_from_paper": delta,
        "pairs": rows,
    }


@app.local_entrypoint()
def main(dataset: str = "mini", limit: int = 4, seed: int = 22, output: str = "", model: str = "dam"):
    if dataset not in {"demo", "mini"}:
        raise ValueError("dataset must be demo or mini")
    if model not in {"dam", "v2", "both"}:
        raise ValueError("model must be dam, v2, or both")
    mini = prepare_mini.remote(limit, seed) if dataset == "mini" else None
    variants = ("dam", "v2") if model == "both" else (model,)
    if mini is None:
        shards = [(None, 0)]
    else:
        shard_size = 5
        shards = [
            ({**mini, "pairs": mini["pairs"][start:start + shard_size]}, start)
            for start in range(0, len(mini["pairs"]), shard_size)
        ]
    requests = [(dataset, seed, shard, variant, start) for variant in variants for shard, start in shards]
    by_variant = {variant: [] for variant in variants}
    for report in evaluate.starmap(requests):
        by_variant[report["model"]].append(report)
    summaries = {variant: summarize(reports) for variant, reports in by_variant.items()}
    result = summaries if model == "both" else summaries[model]
    prefix = "" if model == "dam" else f"{model}-"
    suffix = f"-{limit}" if dataset == "mini" and limit != 4 else ""
    report_name = f"{prefix}{dataset}{suffix}"
    path = Path(output or f"artifacts/{report_name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, allow_nan=False)
    path.write_text(report + "\n", encoding="utf-8")
    print(report)
