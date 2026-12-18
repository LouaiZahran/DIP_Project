"""Native-resolution cross-dataset evaluation with original and offset patch grids."""
import json
import random
import sys
import time
from pathlib import Path
import modal
from modal_train import training_image, training_volume, data_cache, build_training_model
from mini_train_data import SOURCE

app = modal.App("xl-presentation-eval")
image = (training_image.add_local_python_source("modal_train", "modal_full_image_eval")
         .add_local_dir("kaggle_mini", "/root/refine", ignore=["**/__pycache__/**"])
         .add_local_file("kaggle_xl/network.py", "/root/refine/network.py")
         .add_local_file("kaggle_xl/parallel.py", "/root/refine/parallel.py")
         .add_local_file("artifacts/calibration-results/20/epoch-20/haze-22-full.pt", "/root/haze.pt"))
root = Path("/runs/bench")


def paired_files(dataset):
    import zipfile
    if dataset == "ohaze":
        archive = zipfile.ZipFile(root/"ohaze.zip")
        items = {name.lower(): name for name in archive.namelist()}
        pairs = [(name, items[key.replace("/hazy/", "/gt/")]) for key, name in items.items()
                 if "/hazy/" in key and key.endswith(".jpg")]
        assert len(pairs) == 45
        order = random.Random(22).sample(sorted(pairs), 45)
        return order, archive.read
    if dataset == "mini":
        from images import SCENES
        pairs = [(SOURCE/level/(name+".png"), SOURCE/"clear"/(name+".png"))
                 for name in SCENES["test"] for level in ("cloud_L1","cloud_L3","cloud_L4","cloud_L2")]
        return pairs, Path.read_bytes
    pairs = json.loads((root/"pairs.json").read_text())
    return pairs, lambda path: (root/"4kid"/path).read_bytes()


@app.function(image=image, gpu="A100-80GB", cpu=4, memory=16384, timeout=3200,
              scaledown_window=2, volumes={"/runs":training_volume,"/cache":data_cache})
def evaluate(dataset, start, count):
    import io, zipfile
    from concurrent.futures import ThreadPoolExecutor
    import torch
    import numpy as np
    from PIL import Image
    import torch.nn.functional as F
    from modal_full_image_eval import full_image_metrics
    sys.path.insert(0,"/root/refine")
    from calibrate import Calibrator
    torch.manual_seed(22)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = build_training_model("dehazexl-upstream", 1e-4)[0].eval()
    model.load_state_dict(torch.load(root/"xl20.pt", weights_only=True, map_location="cpu"))
    cal = Calibrator("haze").cuda().eval()
    cal.load_state_dict(torch.load("/root/haze.pt", weights_only=True, map_location="cpu")["weights"])
    pairs, read = paired_files(dataset)
    folder = root / ("results-"+dataset)
    folder.mkdir(exist_ok=True)
    print(dataset,len(pairs),pairs[start],flush=True)

    def load(i):
        def rgb(path):
            with Image.open(io.BytesIO(read(path))) as im:
                return torch.from_numpy(np.array(im.convert("RGB"))).permute(2,0,1).contiguous()
        return [rgb(path) for path in pairs[i]]

    def weight(n, shift):
        p = (torch.arange(n,device="cuda")+shift+0.5)%256
        return 0.1 + 0.9*(torch.minimum(p,256-p)/32).clamp_max(1)

    def score(out, gt):
        out = out.clamp(0,1).mul_(255).round_().div_(255)
        result = full_image_metrics(out, gt)
        error = out - gt
        for offset, label in [(256,"original"), (128,"shifted")]:
            total, size = 0, 0
            for axis in (2,3):
                idx = torch.arange(offset, error.shape[axis],256,device="cuda")
                diff = error.index_select(axis,idx)-error.index_select(axis,idx-1)
                total += diff.abs().sum().item()
                size += diff.numel()
            result[label] = total/size
            result[label+"_n"] = size
        result["union"] = sum(result[k]*result[k+"_n"] for k in ("original","shifted"))/(result["original_n"]+result["shifted_n"])
        return result

    @torch.inference_mode()
    def process(i, pair):
        h,gt = [x.cuda().float()[None].div_(255) for x in pair]
        assert h.shape == gt.shape
        height,width = h.shape[-2:]
        def infer(offset):
            side = ((max(height,width)+offset+255)//256)*256
            padded = F.pad(h,(offset,side-width-offset,offset,side-height-offset),mode="replicate")
            torch.manual_seed(22)
            out = model(padded)
            return out[:,:,offset:offset+height,offset:offset+width].contiguous().clamp_(0,1)
        base = infer(0)
        shifted = infer(128)
        a,b = [weight(height,s)[:,None]*weight(width,s)[None,:] for s in (0,128)]
        fusion = torch.lerp(base,shifted,b/(a+b))
        def refine(x):
            output = torch.empty_like(x)
            for y in range(0,height,1024):
                for col in range(0,width,1024):
                    bottom,right = min(y+1024,height),min(col+1024,width)
                    top,left = max(0,bottom-1024),max(0,right-1024)
                    def block(t):
                        patch=t[:,:,top:bottom,left:right]
                        return F.pad(patch,(0,1024-patch.size(3),0,1024-patch.size(2)),mode="replicate")
                    pred=cal(block(h),block(x).mul_(255).round_().div_(255))[0]
                    output[:,:,y:bottom,col:right]=pred[:,:,y-top:bottom-top,col-left:right-left]
            return output.clamp_(0,1)
        corrected = refine(base)
        combined = refine(fusion)
        variants = dict(base=base, uniform=(base+shifted)*0.5, fusion=fusion,
                        calibration=corrected, combined=combined)
        metrics = {k:score(v,gt) for k,v in variants.items()}
        record = dict(index=i, files=[str(p) for p in pairs[i]], width=width,height=height,metrics=metrics)
        visual = None
        if i < (12 if dataset=="mini" else 5):
            # Choose by baseline discontinuity alone, independent of proposed methods.
            idx = torch.arange(256,width-128,256,device="cuda")
            error = base-gt
            jump = (error.index_select(3,idx)-error.index_select(3,idx-1)).abs().mean(1)
            bins = F.avg_pool2d(jump,(192,1),(96,1))[0]
            row,col = divmod(bins.argmax().item(),len(idx))
            cx,cy = idx[col].item(),max(128,min(height-128,row*96+96))
            record["center"]=[cx,cy]
            stream=io.BytesIO()
            with zipfile.ZipFile(stream,"w") as z:
                for name,x in dict(hazy=h,gt=gt,base=base,fusion=fusion,calibration=corrected,combined=combined).items():
                    for label,t in [("detail",x[:,:,cy-128:cy+128,cx-128:cx+128]),
                                    ("frame",F.interpolate(x,scale_factor=640/max(width,height),mode="area"))]:
                        im = Image.fromarray(t[0].mul(255).round().byte().permute(1,2,0).cpu().numpy())
                        buf=io.BytesIO()
                        im.save(buf,format="PNG" if label=="detail" else "JPEG",quality=94)
                        z.writestr(name+"-"+label+(".png" if label=="detail" else ".jpg"),buf.getvalue())
            visual=stream.getvalue()
        return record,visual

    with ThreadPoolExecutor(2) as pool:
        jobs={}
        stop=min(len(pairs),start+count)
        for i in range(start,stop):
            for j in range(i,min(i+2,stop)):
                if j not in jobs:
                    jobs[j]=pool.submit(load,j)
            t=time.monotonic()
            record,visual=process(i,jobs.pop(i).result())
            record["seconds"]=time.monotonic()-t
            (folder/f"{i:03}.json").write_text(json.dumps(record,allow_nan=False))
            if visual:
                (folder/f"{i:03}.zip").write_bytes(visual)
            if i%20==0 or visual:
                training_volume.commit()
            yield record
        training_volume.commit()


@app.local_entrypoint()
def main(dataset:str="ohaze", start:int=0, count:int=5):
    dest = Path("artifacts/native")/dataset
    dest.mkdir(parents=True,exist_ok=True)
    for r in evaluate.remote_gen(dataset,start,count):
        (dest/("%03d.json"%r["index"])).write_text(json.dumps(r,indent=2))
        print(dataset,r["index"],round(r["seconds"],2),[round(v["psnr"],3) for v in r["metrics"].values()],flush=True)

@app.function(image=image,volumes={"/runs":training_volume})
def select_daytime():
    from PIL import Image
    data=root/"4kid"
    files=set((data/"index.txt").read_text().splitlines())
    pairs=sorted((p,p.replace("/inputs/","/groundtrues/")) for p in files
                 if "/inputs/" in p and p.lower().endswith(".jpg") and p.replace("/inputs/","/groundtrues/") in files)
    print(len(files),len(pairs),pairs[:2],flush=True)
    if len(pairs)<500:
        raise ValueError("Insufficient paired images")
    unique={Path(h).name:(h,g) for h,g in reversed(pairs)}
    print("unique filenames",len(unique),flush=True)
    sample=random.Random(22).sample(sorted(unique.values()),500)
    for pair in sample[:8]:
        for file in pair:
            with Image.open(data/file) as im:
                print(file,im.size,flush=True)
    (root/"pairs.json").write_text(json.dumps(sample,indent=2))
    training_volume.commit()


@app.local_entrypoint()
def daytime():
    from concurrent.futures import ThreadPoolExecutor
    dest=Path("artifacts/native/4kid")
    dest.mkdir(exist_ok=True,parents=True)
    def shard(offset):
        for r in evaluate.remote_gen("4kid",offset,125):
            (dest/("%03d.json"%r["index"])).write_text(json.dumps(r,indent=2))
            if r["index"]%25==0:
                print(offset,r["index"],r["seconds"],r["metrics"]["base"]["psnr"],flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(shard,range(0,500,125)))
