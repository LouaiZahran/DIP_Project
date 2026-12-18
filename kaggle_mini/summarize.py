"""Summarize calibration and full-scene boundary experiments from Kaggle JSONL files."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1] / "artifacts" / "calibration-results"


def records(path):
    return [json.loads(line) for line in (root / path).read_text().splitlines()]


lines = [
    "# Mini DehazeXL experiments",
    "",
    "Kaggle epoch 5 and 20 weights, seed-22 scene split. PSNR and SSIM average 1024-square crops.",
    "Training uses 15 scenes. Validation uses two scenes and test uses three with four haze levels.",
    "",
    "## Frozen model with residual calibration",
    "",
    "A 32-channel CNN pools RGB and contrast features from the hazy and restored images.",
    "Global attention mixes 32×32 tokens. The output adjusts RGB offset and residual gain.",
    "The haze head uses mean absolute hazy/clear residual divided by 0.25 and clipped to [0,1].",
    "The attention bias is 3 sᵢ(1−sⱼ). Weak supervision uses a 0.01 L1 weight.",
    "The control uses the same architecture with ordinary attention and no haze supervision.",
    "Each run selects its checkpoint by validation PSNR. Disabled removes the bias during inference.",
    "",
    "| Backbone | Variant | Calibrator epoch | Val dB | Test dB | SSIM | Disabled dB |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for epoch in (5, 20):
    data = records(f"{epoch}/results.jsonl")
    for r in data:
        if r["event"] not in ("reference", "test"):
            continue
        val = r["validation"] if "run" in r else r["validation"]["psnr"]
        disabled = f"{r['disabled']['psnr']:.4f}" if r.get("disabled") else "—"
        lines.append(f"| {epoch} | {r.get('run','base')} | {r.get('selected','—')} | {val:.4f} | "
                     f"{r['test']['psnr']:.4f} | {r['test']['ssim']:.6f} | {disabled} |")
lines.extend(["", "The two-epoch screening used 1,024 crops per epoch. Haze steering won by validation PSNR.",
              "Seed 24 stopped during epoch 4. Epoch-20 auxiliary-only and bias-only runs stopped during epoch 6.",
              "These experiments reuse the test scenes and have exploratory status.",
              "", "## Boundary fusion", "",
              "The original RGB image is processed in 1024-square windows. Offset windows include adjacent context.",
              "Uniform and weighted predictions share all forward passes. Weight decreases near 256-pixel seams and window edges.",
              "Jump MAE compares RGB gradients to the clear target across all original 256-pixel grid lines.",
              "The shifted grid introduces other boundaries outside that metric. Band MAE uses four pixels on either side of internal crop seams.",
              "Four grids cost 289 windows per scene versus 64 for the base and 256 for four flips. Two grids cost 145 windows.",
              "Incomplete splits are excluded.", "",
              "| Epoch | Split | Shift | Method | PSNR | SSIM | Band MAE | Jump MAE |",
              "|---:|---|---:|---|---:|---:|---:|---:|"])
data = records("windows.jsonl")
for epoch in (5, 20):
    for split, size in (("validation", 8), ("test", 12)):
        for shift in (384, 128, 640):
            rows = [r for r in data if (r["epoch"],r["split"],r["shift"]) == (epoch,split,shift)]
            if len({(r["scene"],r["level"]) for r in rows}) != size:
                continue
            for key in ("base", "flip", "uniform", "weighted"):
                vals = [mean(r["metrics"][key][i] for r in rows) for i in (0,1,2,4)]
                lines.append(f"| {epoch} | {split} | {shift} | {key} | " +
                             " | ".join(f"{v:.6f}" for v in vals) + " |")
(root / "report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
