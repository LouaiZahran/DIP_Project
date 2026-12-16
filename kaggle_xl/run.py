"""Run a bounded training or benchmark session in a Kaggle notebook."""

import argparse
import json
import math
import os
import shutil
import signal
import time
from pathlib import Path
from statistics import mean

import torch
from torch.utils.tensorboard import SummaryWriter

from data import REVISION, benchmark, eight_k, load_pair
from network import REVISION as MODEL_REVISION, build_model, restore
from parallel import parallel_loss, peaks


class SessionStop(Exception):
    """A recoverable interruption at an update boundary."""


stopping = False


def stop_session(signum, frame):
    global stopping
    stopping = True


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class Storage:
    def __init__(self, args):
        self.root = args.output
        self.root.mkdir(parents=True, exist_ok=True)
        self.repo = args.backup
        if args.resume:
            if self.root.resolve() == args.resume.resolve() or any(self.root.iterdir()):
                raise ValueError("Import a previous output only into an empty run directory")
            # Previous milestones remain accessible in the source notebook.
            shutil.copytree(args.resume, self.root, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("milestones"), copy_function=shutil.copyfile)
            for folder in [self.root, *self.root.rglob("*")]:
                if folder.is_dir():
                    folder.chmod(0o755)
        if self.repo:
            from huggingface_hub import HfApi, snapshot_download

            self.api = HfApi(token=os.environ["HF_TOKEN"])
            info = self.api.dataset_info(self.repo)
            if not info.private:
                raise ValueError("Use a dedicated private backup dataset")
            self.parent = info.sha
            if not (self.root / "latest.pt").exists() and info.siblings:
                snapshot_download(self.repo, repo_type="dataset", revision=self.parent,
                                  local_dir=self.root, token=os.environ["HF_TOKEN"],
                                  allow_patterns=["latest.pt", "*.json", "logs/*"])
            elif self.api.file_exists(self.repo, "latest.pt", repo_type="dataset"):
                remote = self.api.hf_hub_download(self.repo, "progress.json", repo_type="dataset",
                                                  revision=self.parent)
                local = json.loads((self.root / "progress.json").read_text())
                remote_progress = json.loads(Path(remote).read_text())
                if remote_progress["config"] != local["config"] or remote_progress["step"] > local["step"]:
                    raise ValueError("Remote run is newer. Resume in an empty output directory")

    def sync(self, training):
        if not self.repo:
            return
        patterns = ["*.json", "logs/*"]
        if training:
            patterns.append("latest.pt")
        commit = self.api.upload_folder(repo_id=self.repo, repo_type="dataset", folder_path=self.root,
                                        allow_patterns=patterns, parent_commit=self.parent,
                                        commit_message="Save DehazeXL session progress")
        self.parent = commit.oid
        print(f"Durable backup {commit.oid}", flush=True)


class Crops:
    def __init__(self, sources, pairs, seen):
        self.sources, self.pairs = sources, pairs
        epoch, offset = divmod(seen, len(pairs))
        generator = torch.Generator().manual_seed(22 + epoch)
        self.order = torch.randperm(len(pairs), generator=generator).tolist()[offset:]
        self.start = seen

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        return load_pair(self.sources, self.pairs[self.order[index]], 22 + self.start + index)


@torch.inference_mode()
def monitor(model, crops, writer, step):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    device = next(model.parameters()).device
    model.eval()
    scores = []
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(22)
        for hazy, clear in crops:
            result = model(hazy[None].to(device, dtype=torch.float32).div_(255))[0]
            if not result.isfinite().all():
                raise FloatingPointError("Nonfinite validation output")
            output = result.clamp(0, 1).mul(255).round().byte().cpu().numpy()
            scores.append((peak_signal_noise_ratio(clear.numpy(), output, data_range=255),
                           structural_similarity(clear.numpy(), output, channel_axis=0, data_range=255)))
    model.train()
    psnr, ssim = map(mean, zip(*scores))
    writer.add_scalar("validation/psnr", psnr, step)
    writer.add_scalar("validation/ssim", ssim, step)
    writer.flush()
    print(f"Validation step {step}: PSNR {psnr:.4f} dB, SSIM {ssim:.6f}", flush=True)


def train(args, store, model, sources, pairs, state, deadline, validation):
    steps_per_epoch = math.ceil(len(pairs) / args.batch)
    config = dict(source=REVISION, model=MODEL_REVISION, epochs=args.epochs, seed=22,
                  train_pairs=len(pairs), crop=2048, batch=args.batch, learning_rate=0.001,
                  optimizer="Adam", objective="L1", schedule="cosine", minimum_lr=1e-6)
    step = 0
    seen = 0
    epoch_loss = 0.0
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(pairs), eta_min=config["minimum_lr"]
    )
    if state:
        old_batch = state["config"]["batch"]
        if state["config"] != {**config, "batch": old_batch}:
            raise ValueError("Resume with the original training settings, including schedule length")
        optimizer.load_state_dict(state["optimizer"])
        step, epoch_loss = state["step"], state["epoch_loss"]
        seen = state.get("seen", step * old_batch)
        if "seen" not in state:
            epoch_loss *= old_batch
        scheduler.last_epoch = seen
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        if "second_rng" in state:
            torch.cuda.set_rng_state(state["second_rng"], 1)
        state.clear()
    writer = SummaryWriter(str(store.root / "logs" / "train"), purge_step=step + 1, flush_secs=30)
    writer.add_text("run/settings", json.dumps(config), step)
    print(f"Starting at update {step}, {steps_per_epoch} updates per epoch", flush=True)
    last_save = last_sync = time.monotonic()
    saved_step = synced_step = step

    def save():
        nonlocal last_save, saved_step
        writer.flush()
        if shutil.disk_usage(store.root).free < 2 * 1024**3:
            raise OSError("Insufficient space for an atomic checkpoint")
        tmp = store.root / "latest.tmp"
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(), config=config, step=step,
                        seen=seen, second_rng=torch.cuda.get_rng_state(1), epoch_loss=epoch_loss), tmp)
        tmp.replace(store.root / "latest.pt")
        atomic_json(store.root / "progress.json", dict(step=step, seen=seen, epoch=seen / len(pairs),
                                                       config=config))
        last_save = time.monotonic()
        saved_step = step
        print(f"Checkpoint saved at update {step}", flush=True)
        if step % 100 == 0 or seen % len(pairs) == 0:
            latest = store.root / "latest.pt"
            dest = store.root / "milestones" / f"step-{step:06d}.pt"
            if shutil.disk_usage(store.root).free > latest.stat().st_size + 3 * 1024**3:
                try:
                    dest.parent.mkdir(exist_ok=True)
                    shutil.copyfile(latest, dest.with_suffix(".tmp"))
                    dest.with_suffix(".tmp").replace(dest)
                    print(f"Retained {dest}", flush=True)
                except OSError as error:
                    dest.with_suffix(".tmp").unlink(missing_ok=True)
                    print(f"Could not retain {dest}: {error}", flush=True)
            else:
                print(f"Skipping {dest} to reserve space for latest.pt", flush=True)

    initial = step
    model.train()
    loss_fn = parallel_loss(model)
    print(f"Two GPUs, global batch {args.batch}, {seen} pairs seen, preparing {len(validation)} validation crops", flush=True)
    crops = [load_pair(sources, pair, 10000 + i) for i, pair in enumerate(validation)]
    if crops:
        monitor(model, crops, writer, step)
    started = time.monotonic()
    previous = started
    try:
        while not stopping and seen < len(pairs) * args.epochs and time.monotonic() < deadline:
            loader = torch.utils.data.DataLoader(
                # Queue one batch of uint8 crops while both GPUs train.
                Crops(sources, pairs, seen), batch_size=None, num_workers=3,
                prefetch_factor=math.ceil(args.batch / 3),
                generator=torch.Generator().manual_seed(22), timeout=240,
            )
            samples = iter(loader)
            for start in range(0, len(loader), args.batch):
                if stopping or time.monotonic() >= deadline or (args.steps and step - initial >= args.steps):
                    return
                optimizer.zero_grad(set_to_none=True)
                count = min(args.batch, len(loader) - start)
                batch = []
                for _ in range(count):
                    try:
                        hazy, clear = next(samples)
                    except (OSError, RuntimeError) as error:
                        if step == 0:
                            raise
                        raise SessionStop(f"Input failed at step {step}: {error}") from error
                    if stopping or time.monotonic() >= deadline:
                        return
                    batch.append((hazy, clear))
                inputs, targets = [torch.stack(values) for values in zip(*batch)]
                del batch
                loss = loss_fn(inputs, targets).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                loss_value = loss.item()
                del inputs, targets, loss
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), math.inf, error_if_nonfinite=True)
                lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                seen += count
                # The cosine schedule tracks samples, including a partial final batch.
                scheduler.step(seen)
                step += 1
                epoch_loss += loss_value * count
                writer.add_scalar("train/l1", loss_value, step)
                writer.add_scalar("train/lr", lr, step)
                writer.add_scalar("train/gradient_norm", norm.item(), step)
                if seen % len(pairs) == 0:
                    writer.add_scalar("train/epoch_l1", epoch_loss / len(pairs), step)
                    epoch_loss = 0.0
                elapsed = time.monotonic() - previous
                writer.add_scalar("train/update_seconds", elapsed, step)
                writer.add_scalar("train/pairs_seen", seen, step)
                writer.add_scalar("train/pairs_per_second", count / elapsed, step)
                for index, peak in enumerate(peaks()):
                    writer.add_scalar(f"train/gpu_{index}_peak_gib", peak, step)
                if step <= initial + 10 or step % 10 == 0:
                    print(f"Step {step}, epoch {seen/len(pairs):.4f}, loss {loss_value:.6f}, "
                          f"update {elapsed:.2f}s, elapsed {time.monotonic()-started:.2f}s, "
                          f"peak {peaks()} GiB", flush=True)
                now = time.monotonic()
                sync_due = store.repo and (now - last_sync >= args.backup_minutes * 60 or step == 1)
                if sync_due or now - last_save >= 600 or seen % len(pairs) == 0 or step == initial + 1 or step % 100 == 0:
                    save()
                if sync_due:
                    store.sync(True)
                    synced_step = step
                    last_sync = time.monotonic()
                if crops and (step - initial in (1, 10) or step % 100 == 0) and time.monotonic() < deadline:
                    monitor(model, crops, writer, step)
                previous = time.monotonic()
            del samples
    except SessionStop as error:
        print(f"Stopped early. {error}", flush=True)
    finally:
        if step > saved_step:
            save()
        writer.close()
        if step > synced_step:
            store.sync(True)


def evaluate(args, store, model, sources, pairs, step, deadline):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    model.eval()
    path = store.root / f"{args.mode}-{step}.json"
    ids = [[str(a), str(b)] for a, b in pairs]
    report = dict(step=step, dataset=args.mode, pairs=ids, results=[], complete=False)
    if path.exists():
        report = json.loads(path.read_text())
        if report["pairs"] != ids:
            raise ValueError("Evaluation pair list changed")
    rows = report["results"]
    last_sync = time.monotonic()
    with SummaryWriter(str(store.root / "logs" / args.mode)) as writer:
        try:
            for index in range(len(rows), len(pairs)):
                if stopping or time.monotonic() >= deadline:
                    break
                hazy, clear = load_pair(sources, pairs[index])
                torch.manual_seed(22 + index)
                restored = restore(model, hazy)
                if restored.shape != clear.shape:
                    raise ValueError("Prediction and target dimensions differ")
                psnr = peak_signal_noise_ratio(clear.numpy(), restored.numpy(), data_range=255)
                ssim = structural_similarity(clear.numpy(), restored.numpy(), channel_axis=0, data_range=255)
                rows.append(dict(psnr=float(psnr), ssim=float(ssim), shape=list(clear.shape)))
                report["mean"] = {k: mean(row[k] for row in rows) for k in ("psnr", "ssim")}
                report["complete"] = len(rows) == len(pairs)
                atomic_json(path, report)
                print(f"{args.mode} {len(rows)}/{len(pairs)} {report['mean']}", flush=True)
                for metric in ("psnr", "ssim"):
                    writer.add_scalar(f"{args.mode}/step_{step}/{metric}", rows[-1][metric], index)
                if time.monotonic() - last_sync >= 600:
                    writer.flush()
                    store.sync(False)
                    last_sync = time.monotonic()
            if report["complete"]:
                for metric, value in report["mean"].items():
                    writer.add_scalar(f"test/{args.mode}/{metric}", value, step)
        finally:
            writer.flush()
            store.sync(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "8k", "4kid", "ohaze"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/dehazexl"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--fresh", action="store_true", help="Allow initialization if no checkpoint exists")
    parser.add_argument("--backup", help="Existing private Hugging Face dataset ID")
    parser.add_argument("--backup-minutes", type=int, default=60)
    parser.add_argument("--minutes", type=float, required=True, help="Remaining session and GPU quota, in minutes")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--steps", type=int, default=0, help="Optional update cap for this session")
    parser.add_argument("--paper-count", action="store_true")
    args = parser.parse_args()
    if args.batch < 2 or args.batch % 2:
        parser.error("Use an even global batch for two GPUs")
    if not torch.cuda.is_available():
        parser.error("Enable a Kaggle GPU")
    if not 30 < args.minutes <= 720 or args.epochs < 1 or args.steps < 0 or args.backup_minutes < 1:
        parser.error("Use 31–720 available minutes, positive epochs and backup interval, and nonnegative steps")
    deadline = time.monotonic() + (args.minutes - 30) * 60
    signal.signal(signal.SIGTERM, stop_session)
    signal.signal(signal.SIGINT, stop_session)
    store = Storage(args)
    latest = store.root / "latest.pt"
    state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True) if latest.exists() else None
    training = args.mode == "train"
    if not training and not state:
        parser.error("Evaluation requires a saved training state")
    if training and not state and not args.fresh:
        parser.error("No checkpoint found. Use --fresh only to initialize a new training run")
    if state and state["config"]["model"] != MODEL_REVISION:
        parser.error("The saved model revision differs from the pinned implementation")
    if args.mode in ("train", "8k"):
        sources, train_pairs, test_pairs, validation = eight_k(args.root, args.paper_count)
        pairs = train_pairs if training else test_pairs
        split = dict(revision=REVISION, train=train_pairs, test=test_pairs)
        if validation:
            split["validation"] = validation
        split_file = store.root / "split.json"
        if split_file.exists() and json.loads(split_file.read_text()) != json.loads(json.dumps(split)):
            raise ValueError("Dataset split changed. Check --paper-count and the input files")
        atomic_json(split_file, split)
    else:
        if not args.root:
            parser.error("Mount the requested benchmark and supply --root")
        sources, pairs = None, benchmark(args.root, args.mode)
    torch.manual_seed(22)
    model = build_model(training)
    if state:
        model.load_state_dict(state["model"])
    model.cuda()
    if training:
        train(args, store, model, sources, pairs, state, deadline, validation)
    else:
        evaluate(args, store, model, sources, pairs, state["step"], deadline)


if __name__ == "__main__":
    main()
