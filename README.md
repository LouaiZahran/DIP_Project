# DehazeXL evaluation on Modal

Run the public DehazeXL checkpoint from the Dehazing Attribution Map (DAM) release on paired images. This fork retains the DAM demo and adds a native-resolution 8KDehaze mini evaluation. [CVPR 2025 paper](https://arxiv.org/abs/2504.09621) · [DehazeXL source](https://github.com/CastleChen339/DehazeXL) · [DAM source](https://github.com/fengyanzi/DehazingAttributionMap)

## Native-resolution results

[10-page highlights](artifacts/native/presentation/Highlights.pdf) · [Full report with 22 visual comparisons](artifacts/native/presentation/DehazeXL.pdf) · [Per-image scores](artifacts/native/presentation/per-image.csv) · [Paired comparisons](artifacts/native/presentation/paired.csv)

The same epoch-20 backbone trained on 15 aerial scenes was evaluated on all three datasets. The combined method blends two full-image predictions with grids offset by 128 pixels, then applies the haze calibrator. Metrics average RGB PSNR and SSIM over images.

| Dataset | Pairs | DehazeXL | Combined | Example |
|---|---:|---:|---:|---|
| 8KDehaze-mini | 12 | 29.745 / 0.97683 | 31.149 / 0.97971 | [Solar panels](artifacts/native/mini-001.png) |
| 4KID | 500 | 14.905 / 0.76818 | 15.206 / 0.77730 | [Street](artifacts/native/4kid-000.png) |
| O-HAZE | 45 | 15.795 / 0.57168 | 15.877 / 0.59436 | [Dense haze](artifacts/native/ohaze-000.png) |

![Aligned comparison of hazy input, ground truth and four restorations](artifacts/native/mini-001.png)

Zoom centers highlight difficult vertical seams chosen by baseline gradient error. Boundary weighting reduced gradient error across both grids relative to equal blending on all 557 pairs. The 12 mini pairs share three scenes. The paired analysis uses filename groups to approximate video sequences on 4KID. On O-HAZE, only 22 of 45 images improved in PSNR.

[Native evaluation](native_eval.py) uses [4KID](https://huggingface.co/datasets/AaronCIH/PIR_tar/tree/main/Dehaze) and [O-HAZE](https://www.kaggle.com/datasets/philiphofmann/o-haze) as transfer tests with seed 22. The [summary](artifacts/native/presentation/summary.json) includes the five-image O-HAZE subset. Separate crop studies cover [physical supervision](artifacts/native/physics.json) and [epoch-23 moving averages](artifacts/native/ema23.json).

## Mini experiments

The experiments use 15 training, two validation and three test scenes. Each scene has four haze levels. Compare each intervention with its own backbone because Modal and Kaggle trained separate checkpoints.

- [Modal ablations](artifacts/mini-1024-seed22-ablation-v1/comparison.md) compare haze steering, dual-scale attention and boundary loss after five epochs.
- [Kaggle results](artifacts/calibration-results/report.md) cover residual calibration and boundary-aware fusion. At epoch 20, four-grid fusion raised test PSNR from 30.743 to 31.145 dB and reduced gradient error on the original patch grid by 54.9%. It used 289 windows per scene versus 64 for the baseline.
- [Calibration artifacts](artifacts/calibration-results) include raw metrics, latency measurements, TensorBoard events and 14 small calibration checkpoints. The [backbone training instructions](kaggle_mini/README.md) describe how to generate the separate DehazeXL weights.

Regenerate the tables locally with `python compare_trials.py` (requires Modal) and `python kaggle_mini/summarize.py`. To rerun the experiments, use `modal run --detach --env main modal_train.py --phase ablations` with the prepared mini volume and epoch-5 reference checkpoint, or generate Kaggle notebooks with the commands below. The generator references the original private Kaggle runs. Set the owner and notebook sources to the corresponding runs in your workspace.

```powershell
python kaggle_mini/calibration_notebook.py --epoch 5 --seconds 14500
python kaggle_mini/calibration_notebook.py --epoch 20 --seconds 10300
python kaggle_mini/calibration_notebook.py --windows --epoch 20 --seconds 8490
```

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
modal run --env main modal_eval.py --model v2
modal run --env main modal_eval.py --model both --limit 25
```

The 25-pair run uses all 20 distinct scenes in the mini archive and evaluates five of them at a second haze level. Both checkpoints receive the same pairs in the same order. Modal scores batches of five pairs and combines them into `artifacts/both-mini-25.json`.

The demo run uses the bundled 2048 × 2048 pair. Each run writes a local JSON report in `artifacts/` by default, with image IDs, checkpoint SHA-256, inference times, per-image scores, means, and deltas against Table 2. PSNR and SSIM use `skimage.metrics` on clamped, quantized RGB output, with a range of 255, a 7 × 7 SSIM window, and equal weight per pair. The DAM timing covers the GPU forward pass, including the first pass. The authors confirmed the metric library and shared the full-dataset split seed. [Authors’ evaluation notes](https://github.com/CastleChen339/DehazeXL/issues/19)

The V2 command runs the pinned Hugging Face Space predictor on the same original-resolution pairs. It uses the published config defaults, including FP16 autocast, two tiles per batch, CPU feature caching and blended halos. It scores the predictor's rounded RGB output. V2 timing includes processing from input conversion to restored image, so compare timings with care. [Space source](https://huggingface.co/spaces/fengyanzi/DehazeXLv2/tree/a0b51c8386a7cb6359940f6cf190a08e9ab4d1c3) · [Checkpoint and config](https://huggingface.co/fengyanzi/Dehazexlv2/tree/26439538fcdb61bd24add37836ce6c389dc4a43d)

## Architecture and checkpoints

| Component | CVPR 2025 DehazeXL | GitHub DAM checkpoint | Hugging Face Space V2 |
| --- | --- | --- | --- |
| Encoder | Swin Transformer V2 Tiny | Swin Transformer V2 Tiny | Hybrid convolution and window-attention encoder |
| Context | Two RMSNorm and Hyper Attention blocks on the deepest stitched features | Two RMSNorm and Hyper Attention blocks | Mid-scale cross-tile window attention and deep axial global attention, with gated local mixers |
| Decoder | Swin V2 with transposed-convolution patch expansion | Swin blocks with linear projection and spatial rearrangement | Convolutional decoder with bilinear upsampling and blended 32-pixel tile halos |

The V2 Space loads its own remote-sensing checkpoint. The public DAM weights belong to an earlier DehazeXL implementation. Section 3.1 describes the benchmark architecture, and the standalone DehazeXL source uses the transposed-convolution decoder described there. [Paper, Section 3.1](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Tokenize_Image_Patches_Global_Context_Fusion_for_Effective_Haze_Removal_CVPR_2025_paper.pdf) · [Standalone decoder](https://github.com/CastleChen339/DehazeXL/blob/a15fad4371ffe796e67f1c23195840298de0fd8d/models/DehazeXL/decoders/decoder.py) · [DAM decoder](https://github.com/fengyanzi/DehazingAttributionMap/blob/main/model/dehaze_backbones/xt/decoders/decoder_pre.py) · [V2 model source](https://huggingface.co/spaces/fengyanzi/DehazeXLv2/blob/a0b51c8386a7cb6359940f6cf190a08e9ab4d1c3/dehazexlv2/model.py)

## Measured results

The expanded Modal run scored the same 25 native-resolution pairs with each model. The sample has 20 distinct scenes and 6, 7, 6, and 6 pairs at haze levels L1 through L4.

| 8KDehaze evaluation | Mean PSNR | Mean SSIM | Mean inference time |
| --- | ---: | ---: | ---: |
| Public DAM, 25 mini pairs | 26.09 dB | 0.9771 | 4.82 s |
| Hugging Face V2, same 25 mini pairs | 22.32 dB | 0.9643 | 23.45 s |
| Paper, Table 2 | 32.35 dB | 0.9863 | 4.617 s |

DAM led by 3.77 dB and 0.0129 SSIM, scoring higher on 20 of 25 pairs by PSNR and 16 of 25 by SSIM. V2 averaged 0.44 dB higher at L1. DAM averaged 6.99 dB higher at L3 and 6.37 dB higher at L4. Both used Modal A100 80 GB workers. The timing scopes differ as described above. [25-pair Modal run](https://modal.com/apps/louai0nasr/main/ap-xlMPmZ3BDEKgEfdiHAlCEB)

### Initial four-pair run

| 8KDehaze evaluation | Mean PSNR | Mean SSIM | Mean inference time |
| --- | ---: | ---: | ---: |
| Hugging Face V2, four mini pairs at 8192 × 8192 | 23.11 dB | 0.9637 | 22.79 s |
| Public DAM weights, four mini pairs at 8192 × 8192 | 26.55 dB | 0.9768 | 4.84 s |
| Paper, Table 2 | 32.35 dB | 0.9863 | 4.617 s |

V2 scored 3.44 dB and 0.0131 SSIM below DAM on the same four pairs, and 9.24 dB and 0.0226 SSIM below Table 2. V2 ran on an A100 80 GB PCIe with its default streaming predictor. DAM ran on an A100 SXM4 80 GB using FP32. [V2 run](https://modal.com/apps/louai0nasr/main/ap-h9MqybUVdNtplcCTvacgpp) · [DAM run](https://modal.com/apps/louai0nasr/main/ap-syLRuaXsLViMtvDXz1rEGe)

The authors describe the mini release as a debugging dataset. Membership of the selected scenes in the original test split is unverified. The authors reported losing the paper checkpoints and released an early small-dataset checkpoint for DAM testing. The deltas describe the public checkpoint on this sample and cannot establish whether the original benchmark reproduces. [Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Tokenize_Image_Patches_Global_Context_Fusion_for_Effective_Haze_Removal_CVPR_2025_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Chen_Tokenize_Image_Patches_CVPR_2025_supplemental.pdf) · [Checkpoint discussion](https://github.com/CastleChen339/DehazeXL/issues/3) · [DAM release](https://github.com/fengyanzi/DehazingAttributionMap/releases/tag/weight)

## Run the original attribution demo locally

Install `requirements.txt` in a Python environment with CUDA-enabled PyTorch. Place `weightforDAMtest.pth` in `model/weights/` before running the demo. [DAM release](https://github.com/fengyanzi/DehazingAttributionMap/releases/tag/weight)

```powershell
python Dehaze_Demo.py
```

The demo writes the attribution visualization to `results/test.png`.

## Train on 8KDehaze mini

The training experiment uses the standalone DehazeXL transposed-convolution decoder and the released Inf-Dehaze implementation with encoder head counts `[4, 4, 8, 16]`. Both start from random weights. The seed-22 split holds out scenes before tiling and yields 3,840 training, 512 validation, and 768 test pairs at 1024 × 1024.

```powershell
modal run --env main modal_eval.py::prepare_mini --limit 80 --seed 22
modal run --detach --env main modal_train.py
```

The runner checks whether a batch of four fits first, then trains for five epochs with an effective batch size of four. Each epoch writes a checkpoint and TensorBoard training and validation metrics. An in-progress checkpoint is also saved at step 50 and every 240 steps of an epoch so a restart can resume within that epoch. The test set is scored after selecting the checkpoint with the highest validation PSNR. Checkpoints, logs, and previews are in the `dehaze-training-runs` volume under `mini-1024-seed22`. The local client writes the split and reports to `artifacts/mini-1024-seed22/` when the full run is invoked from the CLI.

After running the batch-size check, submit training as independent jobs on a deployed app if it needs to continue after the local terminal closes. The two models below both passed with a batch size of four. Avoid submitting a second worker for a model that is already running in this output directory.

```powershell
modal deploy --env main modal_train.py
@'
import modal

worker = modal.Function.from_name("dehaze-mini-training", "worker", environment_name="main")
for model in ("dehazexl-upstream", "inf-dehaze-paper-heads"):
    call = worker.spawn(model, "train", 4)
    print(model, call.object_id)
'@ | python -
```

To extend a finished run, pass a total `target_epoch` and the expected `minimum_completed_epoch` to `worker.spawn`. For example, `worker.spawn("dehazexl-upstream", "train", 4, target_epoch=10, minimum_completed_epoch=5)` resumes from the saved optimizer and RNG state. This writes a separate `report-epoch-10.json` and appends the new epochs to the TensorBoard logs.

## Citation

Chen, Jiuchen, Xinyu Yan, Qizhi Xu, and Kaiqi Li. “Tokenize Image Patches: Global Context Fusion for Effective Haze Removal in Large Images.” CVPR 2025, pp. 2258–2268.
