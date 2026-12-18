"""Paired comparisons. Treat repeated haze levels and adjacent video frames as correlated."""
from pathlib import Path
import json
import csv
from collections import defaultdict
import numpy as np

root=Path("artifacts/native")
out=root/"presentation"
rng=np.random.default_rng(22)
results=[]
for key in ("mini","ohaze","4kid"):
    images=[json.loads(p.read_text()) for p in sorted((root/key).glob("*.json"))]
    groups=defaultdict(list)
    for i,row in enumerate(images):
        stem=Path(row["files"][0]).stem
        group=stem if key!="4kid" else (stem.split("_")[0] if "_" in stem else "unprefixed")
        groups[group].append(i)
    ids=list(groups.values())
    samples=rng.integers(len(ids),size=(10000,len(ids)))
    n=np.array(list(map(len,ids)))
    for reference,model in [("base","fusion"),("uniform","fusion"),("base","calibration"),("base","combined")]:
        for metric in ("psnr","ssim","original","shifted","union"):
            base=np.array([r["metrics"][reference][metric] for r in images])
            after=np.array([r["metrics"][model][metric] for r in images])
            diff=after-base
            sums=np.array([diff[idx].sum() for idx in ids])
            boot=sums[samples].sum(1)/n[samples].sum(1)
            lo,hi=np.quantile(boot,[.025,.975])
            win=diff>0 if metric in ("psnr","ssim") else diff<0
            result=dict(dataset=key,comparison=model+" minus "+reference,metric=metric,
                        pairs=len(diff),groups=len(ids),wins=int(win.sum()),mean=diff.mean(),
                        median=np.median(diff),low95=lo,high95=hi)
            if key=="mini":
                result.update(low95="",high95="")
            if (model=="combined" and metric in ("psnr","ssim")) or (reference=="uniform" and metric=="union"):
                print(key,len(ids),model,reference,metric,win.sum(),np.round([diff.mean(),lo,hi],6))
            results.append(result)
with (out/"paired.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=results[0].keys())
    w.writeheader()
    w.writerows(results)
