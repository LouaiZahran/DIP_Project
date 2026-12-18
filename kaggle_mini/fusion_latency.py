"""Measure the incremental cost of blending cached GPU predictions on a T4."""
import json
import statistics
import torch

p = torch.arange(1024, device="cuda")+0.5
d = torch.minimum(p % 256, 256-(p % 256))
w = (0.1+0.9*(d/32).clamp_max(1))*(0.2+0.8*(torch.minimum(p,1024-p)/128).clamp_max(1))
mask = w[:,None]*w[None,:]
patch = torch.rand(3,1024,1024, device="cuda")
out = torch.empty(3,8192,8192,device="cuda")
weights = torch.empty_like(out[0])
positions = [list(range(0,8192,1024)), [0,*range(384,7168,1024),7168]]
coords = [(y,x) for rows in positions for cols in positions for y in rows for x in cols]
results = {}
for mode in ["uniform","weighted","optimized"]:
    times = []
    if mode == "optimized":
        reference = out.clone()
        weights.reciprocal_()
    for i in range(225):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out.zero_()
        if mode != "optimized":
            weights.zero_()
        for y,x in coords:
            area = (...,slice(y,y+1024),slice(x,x+1024))
            if mode == "optimized":
                out[area].addcmul_(patch,mask)
            elif mode == "weighted":
                out[area] += patch*mask
                weights[area] += mask
            else:
                out[area] += patch
                weights[area] += 1
        if mode == "optimized":
            out.mul_(weights)
        else:
            out.div_(weights)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    results[mode] = statistics.median(times[10:])
    print(mode, results[mode])
torch.testing.assert_close(out,reference)
with open("optimized_ms.json","w") as f:
    json.dump(results,f)
