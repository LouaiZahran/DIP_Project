"""Benchmark the trained calibrator architecture on synthetic 1024-square inputs."""
import json
import statistics
import torch
from calibrate import Calibrator

with torch.inference_mode():
    x = torch.rand(1, 3, 1024, 1024, device="cuda")
    y = torch.rand_like(x)
    results = {}
    for mode in ("control", "haze", "dual"):
        model = Calibrator(mode).cuda().eval()
        for _ in range(20):
            model(x, y)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for _ in range(500):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(x, y)
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end))
        results[mode] = dict(median_ms=statistics.median(timings),
                             peak_mib=torch.cuda.max_memory_allocated()/2**20,
                             parameters=sum(p.numel() for p in model.parameters()),
                             device=torch.cuda.get_device_name())
    print(results)
    with open("latency.json", "w") as f:
        json.dump(results, f, indent=2)
