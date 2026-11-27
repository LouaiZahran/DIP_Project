# DehazeXL evaluation on Modal

Run the public DehazeXL checkpoint from the Dehazing Attribution Map (DAM) release on paired images. This fork retains the DAM demo and adds a native-resolution 8KDehaze mini evaluation. [CVPR 2025 paper](https://arxiv.org/abs/2504.09621) · [DehazeXL source](https://github.com/CastleChen339/DehazeXL) · [DAM source](https://github.com/fengyanzi/DehazingAttributionMap)

## Run the evaluation

Run the commands below in PowerShell from the repository root. They use the authenticated `louai0nasr` profile and `main` environment.

```powershell
python -m pip install modal==1.5.3
$env:MODAL_PROFILE = "louai0nasr"
modal run --env main modal_eval.py
```

The default run samples four distinct scenes with seed 22, one at each haze level. A CPU container reads the ZIP directory and fetches only the selected members. An A100 80 GB runs FP32 inference at the original resolution, processing the local encoder and decoder in batches of 16 patches while passing the whole image through the global bottleneck. The Modal volume `dehazexl-eval-cache` caches the public checkpoint and extracted image pairs. [Pinned 8KDehaze mini archive](https://huggingface.co/datasets/fengyanzi/8KDehaze_mini/tree/50f25a102c14ba2cc7090f5d421027643e2acdaf)

```powershell
modal run --env main modal_eval.py --dataset demo
modal run --env main modal_eval.py --dataset mini --limit 8 --seed 22 --output artifacts/mini-8.json
```

The demo run uses the bundled 2048 × 2048 pair. Each run writes a local JSON report in `artifacts/` by default, with image IDs, checkpoint SHA-256, inference times, per-image scores, means, and deltas against Table 2. PSNR and SSIM use `skimage.metrics` on clamped, quantized RGB output, with a range of 255, a 7 × 7 SSIM window, and equal weight per pair. Timing covers the GPU forward pass, including the first pass. The authors confirmed the metric library and shared the full-dataset split seed. [Authors’ evaluation notes](https://github.com/CastleChen339/DehazeXL/issues/19)

## Measured results

| 8KDehaze evaluation | Mean PSNR | Mean SSIM | Mean forward time |
| --- | ---: | ---: | ---: |
| Public DAM weights, four mini pairs at 8192 × 8192 | 26.55 dB | 0.9768 | 4.84 s |
| Paper, Table 2 | 32.35 dB | 0.9863 | 4.617 s |

The four-pair run scored 5.80 dB lower in PSNR and 0.0095 lower in SSIM. The bundled 2048 × 2048 demo pair scored 26.42 dB and 0.9574. [8K subset run](https://modal.com/apps/louai0nasr/main/ap-syLRuaXsLViMtvDXz1rEGe) · [Demo run](https://modal.com/apps/louai0nasr/main/ap-4JMIGBK1xXyb08aMJBcn1Z)

The authors describe the mini release as a debugging dataset. Membership of the selected scenes in the original test split is unverified. The authors reported losing the paper checkpoints and released an early small-dataset checkpoint for DAM testing. The deltas describe the public checkpoint on this sample and cannot establish whether the original benchmark reproduces. [Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Tokenize_Image_Patches_Global_Context_Fusion_for_Effective_Haze_Removal_CVPR_2025_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Chen_Tokenize_Image_Patches_CVPR_2025_supplemental.pdf) · [Checkpoint discussion](https://github.com/CastleChen339/DehazeXL/issues/3) · [DAM release](https://github.com/fengyanzi/DehazingAttributionMap/releases/tag/weight)

## Run the original attribution demo locally

Install `requirements.txt` in a Python environment with CUDA-enabled PyTorch. Place `weightforDAMtest.pth` in `model/weights/` before running the demo. [DAM release](https://github.com/fengyanzi/DehazingAttributionMap/releases/tag/weight)

```powershell
python Dehaze_Demo.py
```

The demo writes the attribution visualization to `results/test.png`.

## Citation

Chen, Jiuchen, Xinyu Yan, Qizhi Xu, and Kaiqi Li. “Tokenize Image Patches: Global Context Fusion for Effective Haze Removal in Large Images.” CVPR 2025, pp. 2258–2268.
