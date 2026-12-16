"""Probe a single global batch on both T4s without activation checkpointing."""
import json
import sys
import time

import torch
from network import build_model
from parallel import parallel_loss


def main():
    batch = int(sys.argv[1])
    torch.manual_seed(22)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = build_model(True, activation_checkpointing=False).cuda()
    loss_fn = parallel_loss(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, foreach=False)
    inputs = torch.randint(0, 256, (batch, 3, 1024, 1024), dtype=torch.uint8)
    targets = torch.randint(0, 256, (batch, 3, 1024, 1024), dtype=torch.uint8)
    steps = []
    try:
        for _ in range(4):
            start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(inputs, targets).mean()
            loss.backward()
            optimizer.step()
            for device in (0, 1):
                torch.cuda.synchronize(device)
            steps.append(time.monotonic() - start)
        print(json.dumps(dict(batch=batch, success=True, seconds=steps,
                              peak_gib=[torch.cuda.max_memory_reserved(i) / 1024**3 for i in (0, 1)])),
              flush=True)
    except torch.cuda.OutOfMemoryError as error:
        print(json.dumps(dict(batch=batch, success=False, reason="out of memory", detail=str(error)[:200])),
              flush=True)


if __name__ == "__main__":
    main()
