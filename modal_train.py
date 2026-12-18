"""Train both models on a scene-disjoint split of 8KDehaze mini."""

import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import modal

from mini_train_data import PairedTiles, TILE_ROOT, prepare_tiles
from modal_train_pilot import LEARNING_RATE, ROOT, SEED, VARIANTS, build_training_model
from modal_train_pilot import image as model_image

app = modal.App("dehaze-mini-training")
data_cache = modal.Volume.from_name("dehazexl-eval-cache")
training_volume = modal.Volume.from_name("dehaze-training-runs", create_if_missing=True)
data_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==2.2.4", "pillow==11.1.0")
    .add_local_python_source("mini_dataset", "mini_train_data", "modal_train_pilot")
)
training_image = (
    model_image.pip_install("tensorboard==2.19.0")
    .add_local_python_source("mini_dataset", "mini_train_data", "modal_train_pilot", "xl_trials")
)
RUN = "mini-1024-seed22"
EPOCHS = 5
BATCH_SIZE = 4
GPU_TIMEOUT = 11_700
CHECKPOINT_INTERVAL = 240


@app.function(image=data_image, cpu=4, memory=8192, timeout=1800, volumes={"/cache": data_cache})
def prepare() -> dict:
    manifest = prepare_tiles()
    data_cache.commit()
    return manifest


def make_loader(scenes: list[str], shuffle_seed: int | None = None, skip_batches: int = 0):
    import torch

    dataset = PairedTiles(scenes)
    if shuffle_seed is not None:
        generator = torch.Generator().manual_seed(shuffle_seed)
        order = torch.randperm(len(dataset), generator=generator).tolist()
        dataset = torch.utils.data.Subset(dataset, order[skip_batches * BATCH_SIZE:])
    return torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE,
        generator=torch.Generator().manual_seed(shuffle_seed or SEED),
        num_workers=2, prefetch_factor=1, pin_memory=True,
    )


def train_step(optimizer, loss_function, hazy, clear, microbatch):
    import torch
    from torch.nn import functional as F

    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(2, device=hazy.device)
    for inputs, targets in zip(hazy.split(microbatch), clear.split(microbatch), strict=True):
        prediction, loss = loss_function(inputs, targets)
        weight = len(inputs) / len(hazy)
        with torch.no_grad():
            totals[0] += loss.detach() * weight
            totals[1] += F.l1_loss(prediction, targets) * weight
        (loss * weight).backward()
    if not torch.isfinite(totals).all():
        raise FloatingPointError("Nonfinite training loss")
    optimizer.step()
    return totals


def on_gpu(batch):
    import torch

    return tuple(item.to("cuda", dtype=torch.float32, non_blocking=True).div_(255) for item in batch[:2])


def psnr_ssim(prediction, target):
    import torch

    x = prediction.clamp(0, 1).mul(255).round().div(255)
    mse = (x - target).square().flatten(1).mean(1)
    psnr = -10 * torch.log10(mse.clamp_min(torch.finfo(mse.dtype).tiny))
    score = ssim_map(x, target)
    return torch.stack((psnr, score.flatten(1).mean(1)), dim=1)


def ssim_map(x, y):
    from torch.nn import functional as F

    def box(tensor):
        return F.avg_pool2d(F.avg_pool2d(tensor, (1, 7), stride=1), (7, 1), stride=1)

    ux, uy = box(x), box(y)
    uxx, uyy, uxy = ux.square(), uy.square(), ux * uy
    vx = (box(x.square()) - uxx) * (49 / 48)
    vy = (box(y.square()) - uyy) * (49 / 48)
    vxy = (box(x * y) - uxy) * (49 / 48)
    return ((2 * uxy + 0.01**2) * (2 * vxy + 0.03**2)) / (
        (uxx + uyy + 0.01**2) * (vx + vy + 0.03**2)
    )


def evaluate(model, scenes, microbatch, writer, split, epoch):
    import torch
    from torch.nn import functional as F

    model.eval()
    sums = torch.zeros((len(scenes), 4, 2), dtype=torch.float64)
    counts = torch.zeros((len(scenes), 4), dtype=torch.int64)
    from xl_trials import seam_errors
    seam = torch.zeros(2, dtype=torch.float64)
    preview = None
    with torch.inference_mode():
        for batch in make_loader(scenes):
            hazy, clear = on_gpu(batch)
            predictions = torch.cat([model(chunk) for chunk in hazy.split(microbatch)])
            if not predictions.isfinite().all():
                raise FloatingPointError(f"Nonfinite {split} predictions")
            seam += torch.stack(seam_errors(predictions.clamp(0, 1), clear)).double().sum(1).cpu()
            scores = psnr_ssim(predictions, clear).cpu().double()
            for score, scene, level in zip(scores, batch[2], batch[3], strict=True):
                sums[scene, level] += score
                counts[scene, level] += 1
            if preview is None:
                frames = torch.stack((hazy[0], predictions[0].clamp(0, 1), clear[0]))
                preview = torch.cat(list(F.interpolate(frames, size=(256, 256), mode="area").cpu()), dim=2)
    if not counts.eq(64).all():
        raise ValueError(f"Evaluation did not score each {split} tile exactly once")
    scores = sums / counts.unsqueeze(-1)
    average = scores.mean(dim=(0, 1))
    metrics = {
        "psnr": average[0].item(), "ssim": average[1].item(), "tiles": counts.sum().item(),
        "seam_mae": seam[0].item() / counts.sum().item(),
        "seam_gradient_mae": seam[1].item() / counts.sum().item(),
        "per_scene": {
            name: {"psnr": row[0].item(), "ssim": row[1].item()}
            for name, row in zip(scenes, scores.mean(1), strict=True)
        },
        "per_haze_level": {
            f"L{index}": {"psnr": row[0].item(), "ssim": row[1].item()}
            for index, row in enumerate(scores.mean(0), 1)
        },
    }
    for metric in ("psnr", "ssim"):
        writer.add_scalar(f"{split}/{metric}", metrics[metric], epoch)
    writer.add_image(f"{split}/hazy_restored_clear", preview, epoch)
    return metrics, preview


@app.function(
    image=training_image, gpu="A100-80GB", cpu=2, memory=16384, max_containers=2,
    timeout=GPU_TIMEOUT, volumes={"/cache": data_cache.with_mount_options(read_only=True),
                                  "/runs": training_volume},
)
def worker(
    variant: str, phase: str, microbatch: int = BATCH_SIZE,
    target_epoch: int = EPOCHS, minimum_completed_epoch: int = 0,
) -> dict:
    return run_training(variant, phase, microbatch, target_epoch, minimum_completed_epoch)


def run_training(variant, phase, microbatch, target_epoch, minimum_completed_epoch):
    import gc
    from itertools import islice

    import torch
    from torch.utils.tensorboard import SummaryWriter
    from torchvision.transforms.functional import to_pil_image

    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads((TILE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    scenes = manifest["scenes"]
    model, optimizer, loss_function, architecture = build_training_model(variant, LEARNING_RATE)
    if phase == "trial":
        from xl_trials import configure
        model, optimizer, loss_function, architecture = configure(model, variant, LEARNING_RATE, architecture)
    if phase == "probe":
        model.train()
        for size in (4, 2, 1):
            try:
                durations = []
                torch.cuda.reset_peak_memory_stats()
                tick = perf_counter()
                for batch in islice(make_loader(scenes["train"], SEED), 15):
                    hazy, clear = on_gpu(batch)
                    train_step(optimizer, loss_function, hazy, clear, size)
                    torch.cuda.synchronize()
                    end = perf_counter()
                    durations.append(end - tick)
                    tick = end
                return {
                    "model": variant, "gpu": torch.cuda.get_device_name(), "microbatch": size,
                    "batch_size": BATCH_SIZE, "seconds_per_update": mean(durations[3:]),
                    "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                }
            except torch.OutOfMemoryError:
                print(f"{variant}: microbatch {size} ran out of memory", flush=True)
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        raise RuntimeError(f"No workable microbatch for {variant}")

    directory = Path("/runs") / (TRIAL_RUN if phase == "trial" else RUN) / variant
    directory.mkdir(parents=True, exist_ok=True)
    settings = {
        "model": variant, "architecture": architecture, "manifest": manifest,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
    }
    checkpoints = sorted(directory.glob("epoch-*.pth"), key=lambda path: int(path.stem.split("-")[1]))
    progress_file = directory / "in-progress.pth"
    checkpoint_to_load = checkpoints[-1] if checkpoints else None
    if progress_file.exists() and (
        checkpoint_to_load is None or progress_file.stat().st_mtime > checkpoint_to_load.stat().st_mtime
    ):
        checkpoint_to_load = progress_file
    history = []
    progress = None
    if checkpoint_to_load is not None:
        state = torch.load(checkpoint_to_load, map_location="cpu", weights_only=True)
        saved_settings = {key: value for key, value in state["settings"].items() if key != "epochs"}
        if saved_settings != settings:
            raise ValueError("Existing checkpoint belongs to a different training configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        history = state["history"]
        progress = state.get("progress")
        del state
        position = f"epoch {progress['epoch']}, step {progress['step']}" if progress else f"epoch {len(history)}"
        print(f"{variant}: resumed after {position}", flush=True)

    if not 0 <= minimum_completed_epoch <= len(history) <= target_epoch:
        raise ValueError(f"Found {len(history)} completed epochs, expected at least {minimum_completed_epoch} and at most {target_epoch}")
    if target_epoch < 1 or (progress and progress["epoch"] > target_epoch):
        raise ValueError(f"Target epoch {target_epoch} is incompatible with the saved progress")

    def save_checkpoint(path, progress=None):
        temporary = path.with_suffix(".tmp")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(), "gpu_rng": torch.cuda.get_rng_state(),
            "settings": {**settings, "epochs": target_epoch}, "history": history, "progress": progress,
        }, temporary)
        temporary.replace(path)

    with SummaryWriter(str(directory / "tensorboard")) as writer:
        for epoch in range(len(history) + 1, target_epoch + 1):
            model.train()
            epoch_start = perf_counter()
            totals = torch.zeros(2, device="cuda")
            completed = 0
            if progress is not None and progress["epoch"] == epoch:
                completed = progress["step"]
                totals = torch.tensor(progress["totals"], device="cuda")
                epoch_start -= progress["seconds"]
            batches = make_loader(scenes["train"], SEED + epoch, skip_batches=completed)
            epoch_steps = completed + len(batches)
            for index, batch in enumerate(batches, completed + 1):
                hazy, clear = on_gpu(batch)
                totals += train_step(optimizer, loss_function, hazy, clear, microbatch)
                if index % 100 == 0:
                    step = (epoch - 1) * epoch_steps + index
                    rgb_l1 = (totals[1] / index).item()
                    writer.add_scalar("train/running_rgb_l1", rgb_l1, step)
                    print(f"{variant}: epoch {epoch}/{target_epoch}, step {index}/{epoch_steps}, RGB L1 {rgb_l1:.5f}", flush=True)
                if index == 50 or index % CHECKPOINT_INTERVAL == 0:
                    save_checkpoint(progress_file, {
                        "epoch": epoch, "step": index, "totals": totals.cpu().tolist(),
                        "seconds": perf_counter() - epoch_start,
                    })
                    writer.flush()
                    training_volume.commit()
                    print(f"{variant}: saved progress at epoch {epoch}, step {index}", flush=True)
            train_objective, train_rgb_l1 = (totals / epoch_steps).cpu().tolist()
            writer.add_scalar("train/epoch_rgb_l1", train_rgb_l1, epoch)
            writer.add_scalar("train/epoch_objective", train_objective, epoch)
            validation, _ = evaluate(model, scenes["validation"], microbatch, writer, "validation", epoch)
            history.append({
                "epoch": epoch, "steps": epoch_steps, "train_rgb_l1": train_rgb_l1,
                "train_objective": train_objective, "validation": validation,
                "seconds": perf_counter() - epoch_start,
            })
            checkpoint = directory / f"epoch-{epoch:02}.pth"
            save_checkpoint(checkpoint)
            progress_file.unlink(missing_ok=True)
            writer.flush()
            training_volume.commit()
            print(f"{variant}: saved epoch {epoch}, validation {validation['psnr']:.3f} dB / {validation['ssim']:.5f}", flush=True)

        best = max(history, key=lambda record: record["validation"]["psnr"])["epoch"]
        checkpoint = directory / f"epoch-{best:02}.pth"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        del state
        test, preview = evaluate(model, scenes["test"], microbatch, writer, "test", best)
        suffix = "" if target_epoch == EPOCHS else f"-epoch-{target_epoch:02}"
        to_pil_image(preview).save(directory / f"test-preview{suffix}.png")
        report = {
            **settings, "gpu": torch.cuda.get_device_name(), "microbatch": microbatch,
            "epochs": target_epoch,
            "history": history, "best_epoch": best, "test": test, "checkpoint": checkpoint.name,
            "worker_seconds": perf_counter() - started,
        }
        if phase == "trial" and variant == "boundary-loss":
            baseline = Path("/runs") / RUN / "dehazexl-upstream" / "epoch-05.pth"
            state = torch.load(baseline, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            del state
            report["baseline_test"], _ = evaluate(model, scenes["test"], microbatch, writer, "baseline", 5)
        (directory / f"report{suffix}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        writer.flush()
    training_volume.commit()
    return report


@app.function(image=data_image, timeout=15_000, volumes={"/runs": training_volume})
def coordinate(phase: str, variants: tuple[str, ...]) -> dict:
    destination = Path("/runs") / RUN
    destination.mkdir(parents=True, exist_ok=True)
    result = {}
    if phase in {"all", "prepare"}:
        manifest = prepare.remote()
        result["manifest"] = manifest
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        training_volume.commit()
    if phase == "prepare":
        return result

    probes = []
    for probe in worker.starmap([(variant, "probe", 4) for variant in variants]):
        probes.append(probe)
        print(json.dumps(probe, indent=2))
        filename = f"{probe['model']}-probe"
        result[filename] = probe
        (destination / f"{filename}.json").write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")
    training_volume.commit()
    if phase == "probe":
        return result

    hourly = 3600 * (0.000694 + 2 * 0.0000131 + 16 * 0.00000222)
    estimates = [probe["seconds_per_update"] * (3840 // BATCH_SIZE) * EPOCHS * 1.25 for probe in probes]
    budget = sum(estimates) / 3600 * hourly
    print(f"Projected runs: {[round(seconds / 3600, 2) for seconds in estimates]} hours, about {budget:.2f} USD total", flush=True)
    if budget > 20 or max(estimates) > GPU_TIMEOUT:
        raise RuntimeError("Measured throughput exceeds the allotted training time or credit budget")
    requests = [(probe["model"], "train", probe["microbatch"]) for probe in probes]
    failures = []
    for request, outcome in zip(requests, worker.starmap(requests, return_exceptions=True), strict=True):
        if isinstance(outcome, Exception):
            failures.append(request[0])
            print(f"{request[0]} failed: {outcome}")
            continue
        result[f"{outcome['model']}-report"] = outcome
        print(f"{outcome['model']}: best epoch {outcome['best_epoch']}, test {outcome['test']['psnr']:.3f} dB / {outcome['test']['ssim']:.5f}")
    if failures:
        raise RuntimeError(f"Training failed: {', '.join(failures)}")
    return result


@app.local_entrypoint()
def main(phase: str = "all", model: str = "both"):
    if phase == "ablations":
        return ablations()
    if phase not in {"all", "prepare", "probe", "train"}:
        raise ValueError("phase must be all, prepare, probe, or train")
    variants = VARIANTS if model == "both" else (model,)
    if any(variant not in VARIANTS for variant in variants):
        raise ValueError(f"Unknown model: {model}")
    reports = coordinate.remote(phase, variants)
    destination = ROOT / "artifacts" / RUN
    destination.mkdir(parents=True, exist_ok=True)
    for name, report in reports.items():
        (destination / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


TRIAL_RUN = "mini-1024-seed22-ablation-v1"


@app.function(
    image=training_image, gpu="A100-80GB", cpu=2, memory=16384, max_containers=3,
    timeout=6100, retries=0, volumes={"/cache": data_cache.with_mount_options(read_only=True),
                                      "/runs": training_volume},
)
def trial(variant: str):
    return run_training(variant, "trial", BATCH_SIZE, 5, 0)


@app.function(image=data_image, timeout=7200, cpu=0.125, memory=256)
def run_trials():
    variants = ("haze-steering", "dual-scale", "boundary-loss")
    calls = [(variant, trial.spawn(variant)) for variant in variants]
    for variant, call in calls:
        print(variant, call.object_id, flush=True)
    return {variant: call.get() for variant, call in calls}


def ablations():
    reports = run_trials.remote()
    destination = ROOT / "artifacts" / TRIAL_RUN
    destination.mkdir(parents=True, exist_ok=True)
    for variant, report in reports.items():
        (destination / f"{variant}.json").write_text(json.dumps(report, indent=2))
        print(variant, report["best_epoch"], report["test"], flush=True)
