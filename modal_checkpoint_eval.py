"""Evaluate one DehazeXL checkpoint on the fixed 8KDehaze mini test split."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import modal

from modal_train import (
    BATCH_SIZE,
    LEARNING_RATE,
    RUN,
    SEED,
    TILE_ROOT,
    build_training_model,
    data_cache,
    evaluate,
    training_image,
    training_volume,
)

app = modal.App("dehazexl-checkpoint-eval")
MODEL = "dehazexl-upstream"
RUN_DIRECTORY = Path(RUN) / MODEL
ODD_EPOCHS = (1, 3, 5, 7, 9, 11, 13)
SAVED_TESTS = {5: "report.json", 7: "report-epoch-10.json"}
EVAL_IMAGE = training_image.add_local_python_source("modal_train")
READ_ONLY_VOLUMES = {
    "/cache": data_cache.with_mount_options(read_only=True),
    "/runs": training_volume.with_mount_options(read_only=True),
}


@app.function(
    image=EVAL_IMAGE,
    gpu="L4",
    cpu=2,
    memory=8192,
    timeout=480,
    scaledown_window=2,
    volumes=READ_ONLY_VOLUMES,
)
def score_checkpoint(epoch: int) -> dict:
    return next(score_checkpoints((epoch,)))


@app.function(
    image=EVAL_IMAGE,
    gpu="L4",
    cpu=2,
    memory=8192,
    timeout=1000,
    scaledown_window=2,
    max_containers=1,
    volumes=READ_ONLY_VOLUMES,
)
def score_sweep(epochs: tuple[int, ...]):
    yield from score_checkpoints(epochs)


def score_checkpoints(epochs: tuple[int, ...]):
    started = perf_counter()
    import torch
    from torch.utils.tensorboard import SummaryWriter

    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    manifest = json.loads((TILE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    model, _, _, architecture = build_training_model(MODEL, LEARNING_RATE)
    with TemporaryDirectory() as directory, SummaryWriter(directory) as writer:
        for epoch in epochs:
            path = Path("/runs") / RUN_DIRECTORY / f"epoch-{epoch:02}.pth"
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if state["settings"]["manifest"] != manifest or state["history"][-1]["epoch"] != epoch:
                raise ValueError("Checkpoint does not match the requested epoch and dataset split")
            model.load_state_dict(state["model"])
            del state
            torch.cuda.synchronize()
            scoring_started = perf_counter()
            print(f"Loaded {path.name}, scoring the held-out test split", flush=True)
            metrics, _ = evaluate(model, manifest["scenes"]["test"], BATCH_SIZE, writer, "test", epoch)
            ended = perf_counter()
            yield {
                "model": MODEL,
                "architecture": architecture,
                "checkpoint": str(path),
                "epoch": epoch,
                "manifest": manifest,
                "test": metrics,
                "gpu": torch.cuda.get_device_name(),
                "microbatch": BATCH_SIZE,
                "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "evaluation_seconds": ended - scoring_started,
                "worker_seconds": ended - started,
            }


@app.local_entrypoint()
def main(epoch: int = 15):
    report = score_checkpoint.remote(epoch)
    destination = Path("artifacts") / RUN / f"dehazexl-epoch{epoch:02}-test-l4.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(destination.resolve())
    print(json.dumps(report, indent=2, allow_nan=False))


@app.local_entrypoint()
def sweep():
    destination = Path("artifacts") / RUN / "dehazexl-odd-epochs-test.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    manifest = None
    for epoch, filename in SAVED_TESTS.items():
        saved = json.loads(b"".join(training_volume.read_file((RUN_DIRECTORY / filename).as_posix())))
        if (
            saved["best_epoch"] != epoch
            or saved["checkpoint"] != f"epoch-{epoch:02}.pth"
            or saved["test"]["tiles"] != 768
            or (manifest is not None and saved["manifest"] != manifest)
        ):
            raise ValueError(f"Stored test results do not match epoch {epoch} and the test split")
        manifest = saved["manifest"]
        results[epoch] = {
            "epoch": epoch,
            "checkpoint": saved["checkpoint"],
            "gpu": saved["gpu"],
            "microbatch": saved["microbatch"],
            "test": saved["test"],
            "source": (RUN_DIRECTORY / filename).as_posix(),
        }

    def save_results():
        report = {
            "model": MODEL,
            "manifest": manifest,
            "requested_epochs": ODD_EPOCHS,
            "results": [results[epoch] for epoch in sorted(results)],
        }
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(destination)

    save_results()
    epochs = tuple(epoch for epoch in ODD_EPOCHS if epoch not in results)
    for result in score_sweep.remote_gen(epochs):
        if result.pop("manifest") != manifest or result["test"]["tiles"] != 768:
            raise ValueError("New evaluation does not match the stored test split")
        epoch = result["epoch"]
        results[epoch] = {**result, "source": "L4 sweep"}
        save_results()
        print(f"Epoch {epoch:02}: {result['test']['psnr']:.4f} dB / {result['test']['ssim']:.6f}", flush=True)

    if set(results) != set(ODD_EPOCHS):
        raise RuntimeError("The sweep ended before all requested checkpoints were scored")
    print(destination.resolve())
