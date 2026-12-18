"""Compare the three Modal interventions to the original five-epoch run."""
import json
from pathlib import Path

from modal_train import RUN, TRIAL_RUN

ROOT = Path(__file__).resolve().parent / "artifacts"


def compare():
    output = ROOT / TRIAL_RUN
    baseline = json.loads((ROOT / RUN / "dehazexl-epoch05-report.json").read_text())
    trials = {name: json.loads((output / f"{name}.json").read_text())
              for name in ("haze-steering", "dual-scale", "boundary-loss")}
    reference = trials["boundary-loss"]["baseline_test"]
    for metric in ("psnr", "ssim"):
        if abs(reference[metric] - baseline["test"][metric]) > 1e-4:
            raise ValueError(f"Baseline replay discrepancy in {metric}")
    baseline["test"] = reference
    rows = [
        "# DehazeXL mini ablations",
        "",
        "Five epochs per run, seed 22. Each run uses its highest validation PSNR checkpoint.",
        "Test metrics average 768 crops from three scenes, with four haze levels per scene.",
        "Seam MAE covers four pixels on either side of internal 256-pixel patch boundaries.",
        "Jump MAE measures the error in the RGB difference across those boundaries. Both use [0, 1] RGB.",
        "",
        "| Variant | Epoch | Val dB | Test dB | Δ dB | SSIM | Δ SSIM | Seam MAE | Jump MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    for name, report in {"Baseline": baseline, **trials}.items():
        for key in ("manifest", "batch_size", "microbatch", "learning_rate", "epochs"):
            if report[key] != baseline[key]:
                raise ValueError(f"Mismatch in {name} {key}")
        best = max(report["history"], key=lambda entry: entry["validation"]["psnr"])
        test = report["test"]
        if best["epoch"] != report["best_epoch"] or test["tiles"] != 768:
            raise ValueError(f"Unexpected evaluation for {name}")
        rows.append(f"| {name} | {best['epoch']} | {best['validation']['psnr']:.3f} | "
                    f"{test['psnr']:.3f} | {test['psnr']-reference['psnr']:+.3f} | "
                    f"{test['ssim']:.5f} | {test['ssim']-reference['ssim']:+.5f} | "
                    f"{test['seam_mae']:.6f} | {test['seam_gradient_mae']:.6f} |")
        if name != "Baseline":
            details.extend(["", f"### {name}", "", report["architecture"]["intervention"], ""])
            for group in ("per_scene", "per_haze_level"):
                for label, scores in test[group].items():
                    delta = scores["psnr"] - reference[group][label]["psnr"]
                    details.append(f"- {label}  {delta:+.3f} dB")
    rows.extend(["", "## Test PSNR differences from baseline", *details, ""])
    (output / "comparison.md").write_text("\n".join(rows), encoding="utf8")
    print("\n".join(rows))


if __name__ == "__main__":
    compare()
