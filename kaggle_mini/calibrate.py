"""Matched residual calibration experiments on frozen DehazeXL predictions."""
import argparse
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from images import SCENES, preload
from network import build_model
from train import Crops, permutation, scores
from xl_trials import seam_errors


class Calibrator(nn.Module):
    """Learn smooth RGB offset and detail gain, initialized to identity."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.local = nn.Sequential(nn.Conv2d(15, 32, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.GELU())
        self.qkv = nn.Linear(32, 96)
        self.haze = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
        self.out = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 6, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, hazy, base, disable=False):
        def pool(x):
            return F.avg_pool2d(x, 8)
        a, b = pool(hazy), pool(base)
        std_a = (pool(hazy.square()) - a.square()).clamp_min(0).sqrt()
        std_b = (pool(base.square()) - b.square()).clamp_min(0).sqrt()
        features = self.local(torch.cat((a, b, a-b, std_a, std_b), dim=1))
        tokens = F.avg_pool2d(features, 4).flatten(2).transpose(1, 2)
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)
        severity = self.haze(tokens)
        if self.mode == "dual" and not disable:
            def extend(x):
                grid = x.transpose(1, 2).reshape(len(x), 32, 32, 32)
                return torch.cat((x, F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)), 1)
            k, v = extend(k), extend(v)
        logits = q @ k.transpose(1, 2) / math.sqrt(32)
        if self.mode in ("haze", "bias", "physical", "texture", "shuffled") and not disable:
            quality = (1 - severity) * getattr(self, 'reliability', 1.0)
            if self.mode in ("texture", "shuffled"):
                contrast = F.avg_pool2d(std_a.mean(1, keepdim=True), 4).flatten(2).transpose(1, 2)
                quality = quality * contrast / (contrast + 0.035)
                if self.mode == "shuffled":
                    # Fixed permutation keeps the distribution and breaks spatial correspondence.
                    perm = torch.randperm(quality.size(1), generator=torch.Generator().manual_seed(22))
                    quality = quality.index_select(1, perm.to(quality.device))
            logits = logits + 3 * severity * quality.transpose(1, 2)
        context = (logits.softmax(-1) @ v).transpose(1, 2).reshape(len(q), 32, 32, 32)
        context = F.interpolate(context, scale_factor=4, mode="bilinear", align_corners=False)
        params = self.out(torch.cat((features, context), dim=1))
        shift, gain = F.interpolate(params, scale_factor=8, mode="bilinear", align_corners=False).chunk(2, 1)
        return base + 0.1 * shift + gain * (base-hazy), severity


def log(event, **data):
    record = json.dumps(dict(event=event, elapsed=round(time.monotonic()-START, 1), **data), allow_nan=False)
    print(record, flush=True)
    with open("results.jsonl", "a") as f:
        print(record, file=f)


@torch.no_grad()
def cache_predictions(model, images, root):
    result = {}
    for split, scenes in SCENES.items():
        order = permutation(3840, 1, 0) if split == "train" else range(len(scenes)*256)
        data = Crops(images, scenes, order)
        cache = np.memmap(root / "pred-{}".format(split), mode="w+", dtype="uint8",
                          shape=(len(data), 3, 1024, 1024))
        for i, (h, _, _, _) in enumerate(torch.utils.data.DataLoader(data, batch_size=4)):
            y = model(h.cuda().float().div_(255))
            if not torch.isfinite(y).all():
                raise FloatingPointError("Invalid prediction")
            cache[order[4*i:4*i+4]] = y.clamp(0, 1).mul(255).round().byte().cpu().numpy()
            if i % 200 == 0:
                log("cache", split=split, batch=i)
        cache.flush()
        result[split] = (Crops(images, scenes, range(len(data))), cache)
    return result


def batches(data, indices):
    crops, cache = data
    for start in range(0, len(indices), 4):
        ids = indices[start:start+4]
        pairs = [crops[i][:2] for i in ids]
        yield tuple(torch.from_numpy(np.stack(x)) for x in zip(*pairs)) + (torch.from_numpy(cache[ids]),)


@torch.no_grad()
def measure(model, data, device, ids, full=False, disable=False):
    rows = []
    for batch in batches(data, ids):
        h, y, b = [x.to(device, dtype=torch.float32).div_(255) for x in batch]
        pred = b if model is None else model(h, b, disable)[0].clamp(0, 1)
        if full:
            values = torch.cat((scores(pred, y), torch.stack(seam_errors(pred, y), 1)), 1)
        else:
            mse = (pred.mul(255).round().div(255)-y).square().mean((1, 2, 3))
            values = -10 * mse.clamp_min(1e-12).log10()[:, None]
        rows.append(values.cpu())
    result = torch.cat(rows).double()
    if not full:
        return result.mean().item()
    return dict(zip(("psnr", "ssim", "band", "jump"), result.mean(0).tolist()),
                scenes=result[:, 0].reshape(-1, 256).mean(1).tolist(),
                levels=result[:, 0].reshape(-1, 4, 64).mean((0, 2)).tolist())


def fit(mode, device, data, folder, init, seed, limit, pilot):
    torch.cuda.set_device(device)
    model = Calibrator(mode).to(device)
    model.load_state_dict(init)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    tag = f"{mode}-{seed}-{'pilot' if pilot else 'full'}"
    writer = SummaryWriter(str(folder / tag))
    best, best_epoch = -math.inf, 0
    epochs = 2 if pilot else (7 if folder.name == "epoch-20" else 60)
    for epoch in range(1, epochs+1):
        if time.monotonic() >= limit:
            break
        ids = permutation(3840, seed*100+epoch, 0)
        losses = []
        for batch in batches(data["train"], ids[:1024] if pilot else ids):
            if time.monotonic() >= limit:
                break
            h, y, b = [x.to(device, dtype=torch.float32).div_(255) for x in batch]
            pred, severity = model(h, b)
            loss = (pred-y).abs().mean() + 2 * (pred-y).square().mean()
            if mode in ("haze", "auxiliary"):
                target = F.avg_pool2d((h-y).abs().mean(1, keepdim=True), 32).flatten(2).transpose(1, 2)
                loss = loss + 0.01 * F.l1_loss(severity, (target/0.25).clamp_max(1))
            if mode in ("physical", "texture", "shuffled"):
                rgb = F.avg_pool2d(h, 8).flatten(2)
                indices = rgb.amin(1).topk(16, 1).indices[:, None].expand(-1, 3, -1)
                air = rgb.gather(2, indices).mean(2)[:, :, None, None]
                def pool(t):
                    return F.avg_pool2d(t.mean(1, keepdim=True), 32).flatten(2).transpose(1, 2)
                energy = pool((y-air).square())
                transmission = (pool((h-air)*(y-air))/(energy+1e-6)).clamp(0, 1)
                confidence = energy/(energy+0.005)
                loss = loss + 0.01*((severity-1+transmission).abs()*confidence).sum()/confidence.sum().clamp_min(1e-6)
            if mode == "boundary":
                band, jump = seam_errors(pred, y)
                loss = loss + 0.05 * (band+jump).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        if not losses:
            break
        val = measure(model, data["validation"], device, list(range(512)))
        writer.add_scalar("validation/psnr", val, epoch)
        writer.add_scalar("train/loss", np.mean(losses), epoch)
        writer.flush()
        if val > best:
            best, best_epoch = val, epoch
            torch.save(dict(weights=model.state_dict(), epoch=epoch, psnr=val, mode=mode,
                            seed=seed, updates=len(losses)), folder / (tag+".tmp"))
            os.replace(folder / (tag+".tmp"), folder / (tag+".pt"))
        log("validation", run=tag, epoch=epoch, updates=len(losses), psnr=val, best=best)
        if epoch - best_epoch >= 6:
            break
        if epoch % 5 == 0:
            opt.param_groups[0]["lr"] *= 0.7
    writer.close()
    return best, tag


def evaluate_selected(folder, tag, data, ids, epoch, val):
    state = torch.load(folder / (tag+".pt"), map_location="cpu", weights_only=True)
    net = Calibrator(state["mode"]).cuda().eval()
    net.load_state_dict(state["weights"])
    result = measure(net, data["test"], 0, ids, True)
    ablated = measure(net, data["test"], 0, ids, True, True) if state["mode"] in ("haze","dual","bias","physical","texture","shuffled") else None
    log("test", epoch=epoch, run=tag, selected=state["epoch"], validation=val,
        test=result, disabled=ablated)


def experiment(model, images, root, epoch, end, physical=False):
    folder = Path(f"epoch-{epoch}")
    folder.mkdir(exist_ok=True)
    source, = Path("/kaggle/input").rglob(f"epoch-{epoch:03d}.pt")
    model.module.load_state_dict(torch.load(source, weights_only=True, map_location="cpu"))
    log("backbone", epoch=epoch)
    data = cache_predictions(model, images, root)
    ids = list(range(768))
    log("reference", epoch=epoch, validation=measure(None, data["validation"], 0, list(range(512)), True),
        test=measure(None, data["test"], 0, ids, True))
    with ThreadPoolExecutor(2) as pool:
        def pair(modes, seed, limit, pilot=False):
            torch.manual_seed(seed)
            init = Calibrator("control").state_dict()
            futures = [pool.submit(fit, mode, i, data, folder, init, seed, limit, pilot)
                       for i, mode in enumerate(modes)]
            return [f.result() for f in futures]
        if physical:
            for seed in (22, 23, 24):
                for modes in (("physical", "control"), ("texture", "shuffled")):
                    if time.monotonic() > end-700:
                        return
                    for val, tag in pair(modes, seed, end-300):
                        if math.isfinite(val):
                            evaluate_selected(folder, tag, data, ids, epoch, val)
            return
        if epoch == 20:
            # Separate the effect of weak supervision from the attention bias.
            for modes in (("control", "haze"), ("auxiliary", "bias")):
                runs = pair(modes, 22, end-240)
                for val, tag in runs:
                    if not math.isfinite(val):
                        continue
                    evaluate_selected(folder, tag, data, ids, epoch, val)
            return
        ranking = {}
        for modes in (("control", "haze"), ("dual", "boundary")):
            for mode, (val, _) in zip(modes, pair(modes, 22, end-240, True)):
                ranking[mode] = val
        winner = max(("haze", "dual", "boundary"), key=ranking.get)
        log("screen", epoch=epoch, ranking=ranking, winner=winner)
        seed = 22
        while time.monotonic() < end-420:
            runs = pair(("control", winner), seed, end-210)
            for val, tag in runs:
                if not math.isfinite(val):
                    continue
                evaluate_selected(folder, tag, data, ids, epoch, val)
            seed += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--physical", action="store_true")
    args = parser.parse_args()
    START = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(22)
    root = Path("/kaggle/temp/calibration")
    root.mkdir(exist_ok=True, parents=True)
    log("start", free=shutil.disk_usage(root).free, devices=torch.cuda.device_count())
    images = preload(permutation(3840, 1, 0), root)
    model = nn.DataParallel(build_model(True, activation_checkpointing=False).cuda().eval(), [0, 1])
    experiment(model, images, root, args.epoch, START + args.seconds, args.physical)
    log("complete")
