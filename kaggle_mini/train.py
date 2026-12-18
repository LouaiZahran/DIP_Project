"""Train the original mini experiment on Kaggle with bounded, resumable sessions."""
import argparse
import copy
import math
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from network import build_model
from parallel import parallel_loss

from images import SCENES, crop, keys, preload
from mini_dataset import REVISION

SEED = 22


def permutation(size, epoch, skip):
    return torch.randperm(size, generator=torch.Generator().manual_seed(SEED + epoch)).tolist()[skip:]


class Crops:
    def __init__(self, images, scenes, indices):
        self.images, self.scenes, self.indices = images, scenes, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        pair = [crop(self.images[key].result(), index) for key in keys(self.scenes, index)]
        return (*pair, index // 256, index // 64 % 4)


def loader(images, scenes, batch, epoch=None, skip=0):
    size = len(scenes) * 256
    indices = range(size) if epoch is None else permutation(size, epoch, skip)
    return torch.utils.data.DataLoader(Crops(images, scenes, indices), batch_size=batch,
                                       num_workers=0, pin_memory=True,
                                       generator=torch.Generator().manual_seed(SEED + (epoch or 0)))


def scores(prediction, target):
    x = prediction.clamp(0, 1).mul(255).round().div(255)
    mse = (x - target).square().flatten(1).mean(1)
    psnr = -10 * torch.log10(mse.clamp_min(torch.finfo(mse.dtype).tiny))
    def box(v):
        return F.avg_pool2d(F.avg_pool2d(v, (1, 7), stride=1), (7, 1), stride=1)
    ux, uy = box(x), box(target)
    uxx, uyy, uxy = ux.square(), uy.square(), ux * uy
    vx = (box(x.square()) - uxx) * (49 / 48)
    vy = (box(target.square()) - uyy) * (49 / 48)
    vxy = (box(x * target) - uxy) * (49 / 48)
    ssim = ((2 * uxy + 0.01**2) * (2 * vxy + 0.03**2)) / (
        (uxx + uyy + 0.01**2) * (vx + vy + 0.03**2))
    return torch.stack((psnr, ssim.flatten(1).mean(1)), 1)


@torch.inference_mode()
def evaluate(model, root, scenes, batch, name):
    model.eval()
    sums = torch.zeros((len(scenes), 4, 2), dtype=torch.float64)
    counts = torch.zeros((len(scenes), 4), dtype=torch.int64)
    predictor = torch.nn.DataParallel(model, device_ids=[0, 1])
    for hazy, clear, scene, level in loader(root, scenes, batch):
        hazy, clear = hazy.cuda().float().div_(255), clear.cuda().float().div_(255)
        output = predictor(hazy)
        if not output.isfinite().all():
            raise FloatingPointError("Nonfinite validation prediction")
        values = scores(output, clear).cpu().double()
        for value, si, li in zip(values, scene, level):
            sums[si, li] += value
            counts[si, li] += 1
    if not counts.eq(64).all():
        raise ValueError(f"Incomplete {name} crops")
    values = (sums / counts.unsqueeze(-1)).mean((0, 1))
    return dict(psnr=values[0].item(), ssim=values[1].item(), crops=counts.sum().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/mini-run"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--microbatch", type=int, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--minutes", type=float, default=600)
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--decay-until", type=int, help="Final epoch for cosine decay and EMA")
    args = parser.parse_args()
    if args.microbatch < 2 or args.microbatch % 2 or args.batch % args.microbatch:
        parser.error("Use an even two-GPU microbatch that divides the effective batch")
    if torch.cuda.device_count() < 2:
        parser.error("Use Kaggle's two T4 GPUs")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if any(args.output.iterdir()):
            raise ValueError("Resume into an empty output directory")
        # Historical epoch weights remain available in their source notebook output.
        shutil.copytree(args.resume, args.output, dirs_exist_ok=True, copy_function=shutil.copyfile,
                        ignore=shutil.ignore_patterns("epoch-*.pt"))
    names = SCENES["train"] + SCENES["validation"] + SCENES["test"]
    if len(set(names)) != 20 or names != random.Random(SEED).sample(sorted(names), 20):
        raise ValueError("Unexpected scene split")
    settings = dict(dataset_revision=REVISION, scenes=SCENES,
                    batch=args.batch, learning_rate=0.0001, epochs=args.epochs)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = build_model(True, activation_checkpointing=False).cuda()
    loss_fn = parallel_loss(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, foreach=False)
    epoch, seen, step = 1, 0, 0
    loss_sum, history = 0.0, []
    latest = args.output / "latest.pt"
    ema = None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if state["settings"] != settings:
            raise ValueError("Checkpoint training settings differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch, seen, step = state["epoch"], state["seen"], state["step"]
        loss_sum, history = state["loss_sum"], state["history"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        if state.get("decay_until") and args.decay_until != state["decay_until"]:
            raise ValueError("Resume with the saved cosine schedule")
        if args.decay_until:
            ema = copy.deepcopy(model).eval().requires_grad_(False)
            decay_start = state.get("decay_start", step)
            if "ema" in state:
                ema.load_state_dict(state["ema"])
        del state
    if args.decay_until:
        if ema is None or not epoch <= args.decay_until <= args.epochs:
            parser.error("Cosine decay requires a compatible checkpoint and target epoch")
        decay_steps = args.decay_until * (3840 // args.batch) - decay_start
    writer = SummaryWriter(str(args.output / "tensorboard"), purge_step=step + 1, flush_secs=30)
    deadline = time.monotonic() + max(0, args.minutes - 30) * 60
    images = preload(permutation(3840, epoch, seen), Path("/kaggle/temp/mini-images"))
    last_save = 0.0
    def save():
        nonlocal last_save
        writer.flush()
        tmp = args.output / "latest.tmp"
        schedule = {} if ema is None else dict(ema=ema.state_dict(), decay_start=decay_start,
                                               decay_until=args.decay_until)
        torch.save(dict(**schedule, settings=settings, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        epoch=epoch, seen=seen, step=step, loss_sum=loss_sum, history=history,
                        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), tmp)
        os.replace(tmp, latest)
        progress = dict(epoch=epoch, seen=seen, step=step, history=history, settings=settings)
        tmp_json = args.output / "progress.tmp"
        tmp_json.write_text(json.dumps(progress, indent=2), encoding="utf8")
        os.replace(tmp_json, args.output / "progress.json")
        last_save = time.monotonic()
        print(f"Saved epoch {epoch} at {seen} pairs, update {step}", flush=True)

    print(f"Training epoch {epoch}/{args.epochs}, effective batch {args.batch}, "
          f"dual-GPU microbatch {args.microbatch}, seen {seen}", flush=True)
    initial_step = step
    try:
        while epoch <= (args.decay_until or args.epochs) and time.monotonic() < deadline:
            model.train()
            start_epoch = time.monotonic()
            batches = loader(images, SCENES["train"], args.batch, epoch, seen)
            for hazy, clear, _, _ in batches:
                if time.monotonic() >= deadline or (args.max_updates and step - initial_step >= args.max_updates):
                    break
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for inputs, targets in zip(hazy.split(args.microbatch), clear.split(args.microbatch)):
                    loss = loss_fn(inputs, targets).mean() * (len(inputs) / len(hazy))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite loss")
                    loss.backward()
                    total += loss.item()
                if ema is not None:
                    fraction = (step - decay_start) / max(1, decay_steps - 1)
                    lr = 1e-6 + 0.5 * 2.9e-5 * (1 + math.cos(math.pi * fraction))
                    optimizer.param_groups[0]["lr"] = lr
                    writer.add_scalar("train/lr", lr, step + 1)
                optimizer.step()
                if ema is not None:
                    with torch.no_grad():
                        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 0.001)
                seen += len(hazy)
                loss_sum += total * len(hazy)
                step += 1
                writer.add_scalar("train/l1", total, step)
                if step - initial_step <= 10 or step % 100 == 0:
                    print(f"Epoch {epoch}, {seen}/3840, step {step}, loss {total:.6f}, "
                          f"elapsed {time.monotonic()-start_epoch:.1f}s", flush=True)
                if step == initial_step + 1 or time.monotonic() - last_save >= 600:
                    save()
            if seen < 3840:
                break
            val = evaluate(model, images, SCENES["validation"], args.microbatch, "validation")
            selected = model
            comparison = {}
            if ema is not None:
                smooth = evaluate(ema, images, SCENES["validation"], args.microbatch, "ema")
                comparison = {"raw": val, "ema": smooth, "selected": "raw"}
                if smooth["psnr"] > val["psnr"]:
                    selected, val = ema, smooth
                    comparison["selected"] = "ema"
            test = evaluate(selected, images, SCENES["test"], args.microbatch, "test")
            record = dict(epoch=epoch, loss=loss_sum / seen, validation=val, test=test, **comparison)
            history.append(record)
            for name, values in (("validation", val), ("test", test)):
                for metric in ("psnr", "ssim"):
                    writer.add_scalar(f"{name}/{metric}", values[metric], epoch)
            writer.add_scalar("train/epoch_l1", record["loss"], epoch)
            print("Epoch complete", json.dumps(record), flush=True)
            epoch, seen, loss_sum = epoch + 1, 0, 0.0
            save()
            best = max(history, key=lambda r: r["validation"]["psnr"])
            if best["epoch"] == record["epoch"]:
                shutil.copyfile(latest, args.output / "best.tmp")
                os.replace(args.output / "best.tmp", args.output / "best.pt")
            weights_path = args.output / f"epoch-{record['epoch']:03d}.pt"
            torch.save(selected.state_dict(), weights_path.with_suffix(".tmp"))
            os.replace(weights_path.with_suffix(".tmp"), weights_path)
    finally:
        if step:
            save()
        writer.close()
    print("Session complete", flush=True)


if __name__ == "__main__":
    main()
