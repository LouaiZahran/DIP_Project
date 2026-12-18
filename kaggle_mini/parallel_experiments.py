"""Shared entry point for the four private Kaggle experiments."""
import argparse
from pathlib import Path
import json
import math
import random
import subprocess
import sys
import time
import numpy as np
import torch
from PIL import Image
from network import build_model, restore
from calibrate import Calibrator
from train import scores

ROOT = Path("/kaggle/input")


def source(pattern):
    matches = list(ROOT.rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {pattern}, found {len(matches)}")
    return matches[0]


def outdoor():
    files = {str(p).lower(): p for p in ROOT.rglob("*") if p.suffix.lower() == ".jpg"}
    pairs = [(p, files[k.replace("/hazy/", "/gt/")]) for k,p in files.items() if "/hazy/" in k]
    if len(pairs) != 45:
        raise ValueError(f"Found {len(pairs)} outdoor pairs")
    return random.Random(22).sample(sorted(pairs), 45)


def blend_weights(mode, device):
    pos = torch.arange(1024,device=device)+0.5
    if mode == "hann":
        axis = torch.hann_window(1024,periodic=False,device=device).clamp_min(0.01)
    elif mode == "gaussian":
        axis = torch.exp(-0.5*((pos-512)/256).square())
    elif mode == "uniform":
        axis = torch.ones_like(pos)
    else:
        edge = torch.minimum(pos%256,256-pos%256)
        axis = (0.1+0.9*(edge/32).clamp_max(1))*(0.2+0.8*(torch.minimum(pos,1024-pos)/128).clamp_max(1))
    return axis[:,None]*axis[None,:]


@torch.inference_mode()
def boundaries(model, deadline):
    from concurrent.futures import ThreadPoolExecutor
    from images import SCENES, LEVELS, fetch
    from windows import windows, extract, metric
    root = Path("/kaggle/temp/scene")
    root.mkdir(parents=True,exist_ok=True)
    masks = {name:blend_weights(name,"cuda") for name in ("uniform","hann","gaussian","patch")}
    with ThreadPoolExecutor(4) as pool:
        inputs = {(s,l):pool.submit(fetch,(l,s),root) for s in SCENES["validation"]+SCENES["test"]
                  for l in ("clear",*LEVELS)}
        for shift in (128,384,640):
            for (scene,level), job in inputs.items():
                if level=="clear":
                    continue
                if time.monotonic()>deadline-300:
                    return
                def rgb(f):
                    return torch.tensor(np.asarray(f.result()), device="cuda").permute(2,0,1).float()/255
                h, gt = rgb(job), rgb(inputs[scene,"clear"])
                # Keep predictions on the host so all four controls reuse identical model calls.
                coords = windows()+windows(shift,shift)
                cache = []
                for i in range(0,len(coords),4):
                    batch = extract(h,coords[i:i+4])
                    if len(batch)==1:
                        batch = batch.expand(2,-1,-1,-1)
                    cache.extend(model(batch).cpu().unbind())
                values = {}
                for name,mask in masks.items():
                    output = torch.zeros_like(h)
                    denom = torch.zeros_like(h[0])
                    for (y,x),patch in zip(coords,cache):
                        area = (...,slice(y,y+1024),slice(x,x+1024))
                        output[area].addcmul_(patch.cuda(),mask)
                        denom[area] += mask
                    values[name] = metric(output.div_(denom),gt)
                    del output,denom
                save(dict(scene=scene,level=level,shift=shift,metrics=values))


def save(record):
    line = json.dumps(record,allow_nan=False)
    print(line,flush=True)
    with open("experiment.jsonl","a") as out:
        print(line,file=out)


@torch.inference_mode()
def transfer(model,deadline):
    for i,(path,target) in enumerate(outdoor()):
        if time.monotonic()>deadline-180:
            break
        def rgb(file):
            with Image.open(file) as im:
                return torch.from_numpy(np.array(im.convert("RGB"))).permute(2,0,1)
        x,y = rgb(path),rgb(target)
        assert x.shape==y.shape
        # Match the prior full-image inference and limit SSIM memory with stripe reduction.
        def measure(p):
            from train import scores
            mse = (p.float()-y.float()).square().mean()/255**2
            total=0
            h=x.size(1)
            for start in range(0,h-6,128):
                stop = min(start+128,h-6)
                a,b=[z[None,:,start:stop+6].cuda().float()/255 for z in (p,y)]
                total += scores(a,b)[0,1].item()*(stop-start)
            return [-10*math.log10(max(mse.item(),1e-12)),total/(h-6)]
        torch.manual_seed(22)
        base = restore(model,x)
        torch.manual_seed(22)
        flip = restore(model,x.flip(2)).flip(2)
        save(dict(index=i,file=path.name,base=measure(base),
                  flip_mean=measure(((base.float()+flip.float())/2).round())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=["resume","physics","fusion","transfer"])
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(22)
    task=args.task
    path=source("mini-run/latest.pt" if task=="resume" else "epoch-020.pt")
    if args.check:
        state=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
        weights=state["model"] if task=="resume" else state
        model=build_model(True,False).eval()
        model.load_state_dict(weights)
        result=dict(task=task,weights=len(weights))
        if task=="resume":
            assert state["optimizer"]["state"] and state["settings"]["batch"]==4
            result.update(epoch=state["epoch"],step=state["step"])
        if task=="physics":
            for name in ("physical","texture","shuffled"):
                net=Calibrator(name)
                a=torch.rand(1,3,1024,1024)
                out,s=net(a,a)
                (out.mean()+s.mean()).backward()
                assert torch.isfinite(s).all()
        if task=="fusion":
            for name in ("uniform","hann","gaussian","patch"):
                assert blend_weights(name,"cpu").min()>0
        if task=="transfer":
            pairs=outdoor()
            for h,y in pairs:
                with Image.open(h) as a, Image.open(y) as b:
                    assert a.size==b.size
            result["pairs"]=len(pairs)
        save(result)
        return
    if torch.cuda.device_count()<2:
        raise RuntimeError("Select Tesla T4 x2")
    if task=="resume":
        subprocess.run([sys.executable,"-u","train.py","--resume",str(path.parent),"--epochs","50",
                        "--microbatch","2","--batch","4","--minutes","430","--decay-until","30"],check=True)
    elif task=="physics":
        subprocess.run([sys.executable,"-u","calibrate.py","--epoch","20","--physical","--seconds","24500"],check=True)
    else:
        model=build_model(True,False).eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        model.cuda()
        if task=="fusion":
            boundaries(torch.nn.DataParallel(model),time.monotonic()+17400)
        else:
            transfer(model,time.monotonic()+19800)


if __name__=="__main__":
    main()
