"""Boundary-aware fusion over offset windows of the original scene."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from images import SCENES, LEVELS, fetch
from network import build_model
from train import scores
from xl_trials import seam_errors


def positions(offset):
    return sorted(set([0, 7168, *range(offset, 7168, 1024)]))


def windows(dy=0, dx=0):
    return list(product(positions(dy), positions(dx)))


def confidence():
    p = torch.arange(1024, device="cuda") + 0.5
    # Reduce weight near both internal patch seams and the edge of each model input.
    d = torch.minimum(p % 256, 256 - (p % 256))
    w = (0.10 + 0.90 * (d / 32).clamp_max(1)) * (0.2 + 0.8 * (torch.minimum(p,1024-p)/128).clamp_max(1))
    return w[:, None] * w[None, :]


def extract(image, indices):
    return torch.stack([image[:, y:y+1024, x:x+1024] for y, x in indices])


def metric(image, target):
    image.clamp_(0, 1)
    rows = []
    for i in range(0, 64, 4):
        coords = windows()[i:i+4]
        pred, gt = extract(image, coords), extract(target, coords)
        values = scores(pred, gt)
        band, jump = seam_errors(pred, gt)
        rows.append(torch.cat([values, band[:, None], jump[:, None]], 1))
    # Also measure every internal patch boundary, including 1024px window joins.
    jumps = []
    for axis in (1, 2):
        cuts = torch.arange(256, 8192, 256, device=image.device)
        def diff(z):
            return z.index_select(axis, cuts) - z.index_select(axis, cuts-1)
        jumps.append((diff(image) - diff(target)).abs().mean())
    return torch.cat(rows).double().mean(0).tolist() + [torch.stack(jumps).mean().item()]


@torch.inference_mode()
def evaluate(model, hazy, clear, shift, views):
    def rgb(a):
        return torch.from_numpy(np.array(a)).permute(2, 0, 1).cuda().float().div_(255)
    h, gt = rgb(hazy), rgb(clear)
    baseline = torch.empty_like(h)
    flips = torch.zeros_like(h)
    uniform = torch.zeros_like(h)
    weighted = torch.zeros_like(h)
    count = torch.zeros_like(h[0])
    weights = torch.zeros_like(count)
    mask = confidence()
    specs = [(0, 0, ()), (0, 0, (2,)), (0, 0, (3,)), (0, 0, (2, 3)),
             (shift, 0, ()), (0, shift, ()), (shift, shift, ())]
    if views == 2:
        specs = [specs[0], specs[3], specs[-1]]
    for dy, dx, axes in specs:
        coords = windows(dy, dx)
        for i in range(0, len(coords), 4):
            idx = coords[i:i+4]
            inputs = extract(h, idx).flip(axes)
            if len(idx) == 1:
                inputs = inputs.expand(2, -1, -1, -1)
            restored = model(inputs).flip(axes)[:len(idx)]
            for (y, x), patch in zip(idx, restored):
                region = (..., slice(y, y+1024), slice(x, x+1024))
                if dy == dx == 0:
                    flips[region] += patch / views
                    if not axes:
                        baseline[region] = patch
                if not axes:
                    uniform[region] += patch
                    weighted[region] += patch * mask
                    weights[region] += mask
                    count[region] += 1
    uniform.div_(count)
    weighted.div_(weights)
    return {key: metric(img, gt) for key, img in
            (("base", baseline), ("flip", flips), ("uniform", uniform), ("weighted", weighted))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    root = Path("/kaggle/temp/windows")
    root.mkdir(exist_ok=True, parents=True)
    scenes = SCENES["validation"] + SCENES["test"]
    torch.set_num_threads(2)
    with ThreadPoolExecutor(4) as pool:
        images = {(folder, scene): pool.submit(fetch, (folder, scene), root)
                  for scene in scenes for folder in ("clear", *LEVELS)}
        model = torch.nn.DataParallel(build_model(True, False).cuda().eval(), [0, 1])
        for epoch, views, shift in [(20, 4, 384), (5, 4, 384), (20, 2, 128), (5, 2, 128),
                                    (20, 2, 640), (5, 2, 640)]:
            source, = Path("/kaggle/input").rglob(f"epoch-{epoch:03d}.pt")
            model.module.load_state_dict(torch.load(source, weights_only=True, map_location="cpu"))
            for scene in scenes:
                for level in LEVELS:
                    if time.monotonic() - start > args.seconds-160:
                        return
                    values = evaluate(model, images[level, scene].result(), images["clear", scene].result(),
                                      shift, views)
                    line = json.dumps(dict(epoch=epoch, views=views, shift=shift, scene=scene,
                                           split="test" if scene in SCENES["test"] else "validation",
                                           level=level, metrics=values, elapsed=time.monotonic()-start),
                                      allow_nan=False)
                    print(line, flush=True)
                    with open("windows.jsonl", "a") as f:
                        print(line, file=f)


if __name__ == "__main__":
    main()
