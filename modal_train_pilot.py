"""Run bounded single-crop training pilots on Modal."""

import json
from pathlib import Path
from shlex import quote
from statistics import mean, median
from time import perf_counter

import modal

ROOT = Path(__file__).resolve().parent
INF_REVISION = "2fd5470120d0376b9666f83f747c746f85c0ef86"
XL_REVISION = "a15fad4371ffe796e67f1c23195840298de0fd8d"
INF_ENCODER_HEADS = (4, 4, 8, 16)
MINI_REVISION = "50f25a102c14ba2cc7090f5d421027643e2acdaf"
SCENE = "048-078_0.png"
SEED = 22
LEARNING_RATE = 1e-4
STEPS = 50
VARIANTS = ("inf-dehaze-paper-heads", "dehazexl-upstream")

# The upstream FP32 attention path uses PyTorch and does not call FlashAttention.
DEFER_FLASH_IMPORT = r"""
from pathlib import Path

module = Path("/opt/dehazexl/models/DehazeXL/context_encoders/hyper_attn/attention/utils.py")
source = module.read_text()
eager = "from flash_attn import flash_attn_func as flash_attn_func_cuda"
lazy = (
    "def flash_attn_func_cuda(*args, **kwargs):\n"
    "    from flash_attn import flash_attn_func\n"
    "    return flash_attn_func(*args, **kwargs)"
)
if source.count(eager) != 1:
    raise ValueError("The pinned upstream FlashAttention import did not match")
module.write_text(source.replace(eager, lazy))
"""

app = modal.App("dehaze-training-pilots")
cache = modal.Volume.from_name("dehazexl-eval-cache")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("timm==1.0.15", "einops==0.8.1", "pillow==11.1.0", "scikit-image==0.25.2", "numpy==2.2.4")
    .apt_install("git")
    .run_commands(
        "git init /opt/inf-dehaze",
        f"git -C /opt/inf-dehaze fetch --depth 1 https://github.com/fengyanzi/Inf-Dehaze.git {INF_REVISION}",
        "git -C /opt/inf-dehaze checkout FETCH_HEAD -- inf_dehaze configs train.py",
    )
    .run_commands(
        "git init /opt/dehazexl",
        f"git -C /opt/dehazexl fetch --depth 1 https://github.com/CastleChen339/DehazeXL.git {XL_REVISION}",
        "git -C /opt/dehazexl checkout FETCH_HEAD -- models/DehazeXL",
        f"python -c {quote('exec(' + repr(DEFER_FLASH_IMPORT) + ')')}",
    )
    .env({"PYTHONPATH": "/opt/inf-dehaze:/opt/dehazexl"})
)


def build_training_model(variant: str, learning_rate: float):
    import torch
    from torch.nn import functional as F

    if variant == "inf-dehaze-paper-heads":
        from inf_dehaze.model import InfDehaze
        from train import compute_loss, load_config

        config = load_config(Path("/opt/inf-dehaze/configs/dehaze_default.yaml"))
        config["model"]["encoder"]["num_heads"] = list(INF_ENCODER_HEADS)
        model = InfDehaze.from_config(config).cuda()
        architecture = {
            "source_revision": INF_REVISION,
            "encoder_heads": list(INF_ENCODER_HEADS),
            "decoder_heads_in_execution_order": list(reversed(INF_ENCODER_HEADS)),
        }
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        criterion = torch.nn.L1Loss()
        moe_weight = config["training"]["moe_loss_weight"]

        def training_loss(hazy, clear):
            prediction, auxiliary = model(hazy)
            return prediction, compute_loss(prediction, clear, criterion, auxiliary, moe_weight)
    else:
        from models.DehazeXL.decoders.decoder import DehazeXL, PatchExpandConv

        model = DehazeXL().cuda()
        if not isinstance(model.decoder.up_x2, PatchExpandConv):
            raise TypeError("Expected the upstream transposed-convolution decoder")
        architecture = {
            "source_revision": XL_REVISION,
            "decoder_upsampling": "transposed convolution",
            "compatibility_patch": "defer import of FlashAttention, unused in the FP32 run",
        }
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        def training_loss(hazy, clear):
            prediction = model(hazy)
            return prediction, F.l1_loss(prediction, clear)
    return model, optimizer, training_loss, architecture


@app.function(
    image=image, gpu="A100-80GB", cpu=2, memory=8192, max_containers=2,
    timeout=1200, volumes={"/cache": cache.with_mount_options(read_only=True)},
)
def pilot(variant: str, side: int) -> dict:
    import math

    import torch
    from PIL import Image
    from torch.nn import functional as F
    from torchvision.transforms.functional import to_tensor

    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    root = Path("/cache/8kdehaze-mini") / MINI_REVISION / "8Kdehaze_supermini"
    crops = []
    for folder in ("cloud_L3", "clear"):
        with Image.open(root / folder / SCENE) as source:
            left = (source.width - side) // 2
            top = (source.height - side) // 2
            box = (left, top, left + side, top + side)
            crops.append(to_tensor(source.crop(box).convert("RGB")).unsqueeze(0).cuda())
    hazy, clear = crops

    model, optimizer, training_loss, architecture = build_training_model(variant, LEARNING_RATE)

    def psnr(image):
        mse = F.mse_loss(image.clamp(0, 1), clear).item()
        if not math.isfinite(mse) or mse <= 0:
            raise ValueError(f"Unexpected MSE for {variant}: {mse}")
        return -10 * math.log10(mse)

    @torch.no_grad()
    def measure():
        model.eval()
        output = model(hazy)
        values = {"rgb_l1": F.l1_loss(output, clear).item(), "psnr": psnr(output)}
        model.train()
        return values

    hazy_psnr = psnr(hazy)
    before = measure()
    torch.cuda.reset_peak_memory_stats()
    losses, durations = [], []
    for step in range(1, STEPS + 1):
        tick = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        _, loss = training_loss(hazy, clear)
        if not torch.isfinite(loss):
            raise ValueError(f"{variant} produced a nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        durations.append(perf_counter() - tick)
        if step in (1, 5) or step % 10 == 0:
            print(f"{variant} step {step}/{STEPS}: loss={losses[-1]:.6f}, {durations[-1]:.3f} s", flush=True)
    gib = 1024**3
    peak_allocated = torch.cuda.max_memory_allocated() / gib
    peak_reserved = torch.cuda.max_memory_reserved() / gib
    after = measure()
    return {
        "model": variant,
        "source_revision": INF_REVISION if variant == "inf-dehaze-paper-heads" else XL_REVISION,
        "architecture": architecture,
        "dataset_revision": MINI_REVISION,
        "image": f"cloud_L3/{SCENE}",
        "crop_box": box,
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(),
        "precision": "fp32",
        "batch_size": 1,
        "optimizer": type(optimizer).__name__,
        "learning_rate": LEARNING_RATE,
        "parameters": sum(p.numel() for p in model.parameters()),
        "hazy_psnr": hazy_psnr,
        "before": before,
        "after": after,
        "peak_allocated_gib": peak_allocated,
        "peak_reserved_gib": peak_reserved,
        "mean_step_seconds_after_warmup": mean(durations[5:]),
        "median_step_seconds_after_warmup": median(durations[5:]),
        "container_seconds": perf_counter() - started,
        "steps": STEPS,
        "losses": losses,
        "step_seconds": durations,
    }


@app.local_entrypoint()
def main(model: str = "both", size: int = 1024):
    variants = VARIANTS if model == "both" else (model,)
    if any(variant not in VARIANTS for variant in variants):
        raise ValueError("model must be both, inf-dehaze-paper-heads, or dehazexl-upstream")
    if size not in (512, 1024):
        raise ValueError("size must be 512 or 1024")

    failed = []
    results = pilot.starmap([(variant, size) for variant in variants], return_exceptions=True)
    for variant, report in zip(variants, results, strict=True):
        if isinstance(report, Exception):
            print(f"{variant} failed: {report}")
            failed.append(variant)
            continue
        destination = ROOT / "artifacts" / f"pilot-{variant}-{size}.json"
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key not in {"losses", "step_seconds"}}, indent=2))
    if failed:
        raise RuntimeError(f"Pilots failed: {', '.join(failed)}")
