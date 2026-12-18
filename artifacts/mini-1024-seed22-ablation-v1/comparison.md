# DehazeXL mini ablations

Five epochs per run, seed 22. Each run uses its highest validation PSNR checkpoint.
Test metrics average 768 crops from three scenes, with four haze levels per scene.
Seam MAE covers four pixels on either side of internal 256-pixel patch boundaries.
Jump MAE measures the error in the RGB difference across those boundaries. Both use [0, 1] RGB.

| Variant | Epoch | Val dB | Test dB | Δ dB | SSIM | Δ SSIM | Seam MAE | Jump MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 5 | 29.023 | 27.851 | +0.000 | 0.94593 | +0.00000 | 0.041029 | 0.020195 |
| haze-steering | 5 | 29.688 | 27.846 | -0.005 | 0.94437 | -0.00156 | 0.043466 | 0.017049 |
| dual-scale | 5 | 29.590 | 27.388 | -0.463 | 0.94392 | -0.00200 | 0.044029 | 0.019991 |
| boundary-loss | 5 | 29.953 | 27.186 | -0.665 | 0.94344 | -0.00248 | 0.045758 | 0.017331 |

## Test PSNR differences from baseline

### haze-steering

2 * sigmoid(gate) * s_i * (1-s_j), residual MAE / 0.25, auxiliary L1 weight 0.05

- 945695_sw_0  -0.345 dB
- 2697_03_2_20160122_0  +0.977 dB
- 19tcg135890_nw_0  -0.646 dB
- L1  -0.164 dB
- L2  -0.431 dB
- L3  -0.081 dB
- L4  +0.656 dB

### dual-scale

append 2x2 mean-pooled keys and values in both layers

- 945695_sw_0  -0.278 dB
- 2697_03_2_20160122_0  -0.451 dB
- 19tcg135890_nw_0  -0.658 dB
- L1  -0.356 dB
- L2  -0.532 dB
- L3  -0.642 dB
- L4  -0.319 dB

### boundary-loss

0.1 * (4px each side band MAE + target-relative seam gradient MAE) / 2

- 945695_sw_0  -0.344 dB
- 2697_03_2_20160122_0  -0.615 dB
- 19tcg135890_nw_0  -1.035 dB
- L1  -0.687 dB
- L2  -0.747 dB
- L3  -0.784 dB
- L4  -0.441 dB
