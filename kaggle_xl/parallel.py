"""Split one optimizer batch across two T4s and measure the largest safe batch."""

import gc
import json
import time
from pathlib import Path

import torch


class BatchLoss(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, hazy, clear):
        output = self.model(hazy.float().div(255))
        loss = torch.nn.functional.l1_loss(output, clear.float().div(255))
        return loss.reshape(1)


def parallel_loss(model):
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Select the T4 x2 accelerator for dual-GPU training")
    return torch.nn.DataParallel(BatchLoss(model), device_ids=[0, 1])


def peaks():
    return [round(torch.cuda.max_memory_allocated(i) / 1024**3, 3) for i in range(2)]


def measure(loss_fn, optimizer, per_gpu):
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    for i in range(2):
        torch.cuda.reset_peak_memory_stats(i)
    batch = torch.randint(256, (2 * per_gpu, 3, 2048, 2048), dtype=torch.uint8)
    start = time.monotonic()
    loss = loss_fn(batch, batch.flip(-1)).mean()
    loss.backward()
    if not torch.isfinite(loss):
        raise FloatingPointError("Invalid probe loss")
    # Initialize Adam moments once. A zero LR keeps the scratch weights fixed.
    optimizer.step()
    for i in range(2):
        torch.cuda.synchronize(i)
    return time.monotonic() - start


def probe():
    from network import build_model

    print("Devices", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    torch.manual_seed(22)
    model = build_model(True).cuda()
    loss_fn = parallel_loss(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0, foreach=False)
    records = []
    best = 0
    candidate = 1
    upper = None
    while upper is None or best + 1 < upper:
        print(f"Probing {candidate} crops per GPU", flush=True)
        try:
            seconds = measure(loss_fn, optimizer, candidate)
            peak = peaks()
            safe = all(peak[i] + 0.75 < torch.cuda.get_device_properties(i).total_memory / 1024**3
                       for i in range(2))
            record = dict(per_gpu=candidate, seconds=seconds, peak_gib=peak, safe=safe)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() and "outofmemoryerror" not in str(exc).lower():
                raise
            record = dict(per_gpu=candidate, safe=False, oom=True)
        records.append(record)
        print(json.dumps(record), flush=True)
        if record["safe"]:
            best = candidate
        else:
            upper = candidate
        candidate = best * 2 if upper is None else (upper + best) // 2
    if not best:
        raise RuntimeError("No viable 2048-square batch")
    confirmation = [measure(loss_fn, optimizer, best) for _ in range(2)]
    report = dict(batch=2 * best, records=records, confirmation_seconds=confirmation, peak_gib=peaks())
    Path("batch-probe.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    probe()
