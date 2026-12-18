# Mini DehazeXL experiments

Kaggle epoch 5 and 20 weights, seed-22 scene split. PSNR and SSIM average 1024-square crops.
Training uses 15 scenes. Validation uses two scenes and test uses three with four haze levels.

## Frozen model with residual calibration

A 32-channel CNN pools RGB and contrast features from the hazy and restored images.
Global attention mixes 32×32 tokens. The output adjusts RGB offset and residual gain.
The haze head uses mean absolute hazy/clear residual divided by 0.25 and clipped to [0,1].
The attention bias is 3 sᵢ(1−sⱼ). Weak supervision uses a 0.01 L1 weight.
The control uses the same architecture with ordinary attention and no haze supervision.
Each run selects its checkpoint by validation PSNR. Disabled removes the bias during inference.

| Backbone | Variant | Calibrator epoch | Val dB | Test dB | SSIM | Disabled dB |
|---|---|---:|---:|---:|---:|---:|
| 5 | base | — | 29.9271 | 27.0648 | 0.940874 | — |
| 5 | control-22-full | 1 | 29.6501 | 27.4964 | 0.939886 | — |
| 5 | haze-22-full | 5 | 30.3400 | 28.1460 | 0.946189 | 28.1677 |
| 5 | control-23-full | 2 | 30.3810 | 27.0306 | 0.940736 | — |
| 5 | haze-23-full | 2 | 30.3405 | 27.4345 | 0.943307 | 27.4818 |
| 5 | control-24-full | 3 | 30.2095 | 28.0191 | 0.941620 | — |
| 5 | haze-24-full | 2 | 29.5532 | 28.2435 | 0.942252 | 28.2866 |
| 20 | base | — | 29.8834 | 30.7425 | 0.976014 | — |
| 20 | control-22-full | 7 | 28.8119 | 31.2864 | 0.977026 | — |
| 20 | haze-22-full | 7 | 28.6435 | 31.3484 | 0.977006 | 31.3474 |
| 20 | auxiliary-22-full | 1 | 28.6315 | 31.2088 | 0.976748 | — |
| 20 | bias-22-full | 2 | 28.6202 | 31.2785 | 0.976885 | 31.2793 |

The two-epoch screening used 1,024 crops per epoch. Haze steering won by validation PSNR.
Seed 24 stopped during epoch 4. Epoch-20 auxiliary-only and bias-only runs stopped during epoch 6.
These experiments reuse the test scenes and have exploratory status.

## Boundary fusion

The original RGB image is processed in 1024-square windows. Offset windows include adjacent context.
Uniform and weighted predictions share all forward passes. Weight decreases near 256-pixel seams and window edges.
Jump MAE compares RGB gradients to the clear target across all original 256-pixel grid lines.
The shifted grid introduces other boundaries outside that metric. Band MAE uses four pixels on either side of internal crop seams.
Four grids cost 289 windows per scene versus 64 for the base and 256 for four flips. Two grids cost 145 windows.
Incomplete splits are excluded.

| Epoch | Split | Shift | Method | PSNR | SSIM | Band MAE | Jump MAE |
|---:|---|---:|---|---:|---:|---:|---:|
| 5 | validation | 384 | base | 29.927146 | 0.953318 | 0.029781 | 0.021027 |
| 5 | validation | 384 | flip | 30.242764 | 0.965071 | 0.028920 | 0.018036 |
| 5 | validation | 384 | uniform | 30.019612 | 0.954352 | 0.028790 | 0.016560 |
| 5 | validation | 384 | weighted | 30.073196 | 0.954842 | 0.028370 | 0.013886 |
| 5 | validation | 128 | base | 29.927146 | 0.953318 | 0.029781 | 0.021027 |
| 5 | validation | 128 | flip | 30.112941 | 0.961497 | 0.029307 | 0.019117 |
| 5 | validation | 128 | uniform | 30.013933 | 0.954204 | 0.028784 | 0.016452 |
| 5 | validation | 128 | weighted | 30.059389 | 0.954663 | 0.028447 | 0.013915 |
| 5 | validation | 640 | base | 29.927146 | 0.953318 | 0.029781 | 0.021027 |
| 5 | validation | 640 | flip | 30.112941 | 0.961497 | 0.029307 | 0.019117 |
| 5 | validation | 640 | uniform | 30.018438 | 0.954249 | 0.028772 | 0.016533 |
| 5 | validation | 640 | weighted | 30.063378 | 0.954684 | 0.028426 | 0.014046 |
| 5 | test | 384 | base | 27.064802 | 0.940874 | 0.044593 | 0.019512 |
| 5 | test | 384 | flip | 27.239999 | 0.952789 | 0.044091 | 0.016254 |
| 5 | test | 384 | uniform | 27.120497 | 0.942123 | 0.043879 | 0.015309 |
| 5 | test | 384 | weighted | 27.153234 | 0.942709 | 0.043580 | 0.012799 |
| 5 | test | 128 | base | 27.064802 | 0.940874 | 0.044593 | 0.019512 |
| 5 | test | 128 | flip | 27.167572 | 0.949109 | 0.044374 | 0.017522 |
| 5 | test | 128 | uniform | 27.116222 | 0.941926 | 0.043894 | 0.015262 |
| 5 | test | 128 | weighted | 27.144508 | 0.942466 | 0.043644 | 0.012887 |
| 20 | validation | 384 | base | 29.883363 | 0.982269 | 0.030585 | 0.018990 |
| 20 | validation | 384 | flip | 30.017499 | 0.985281 | 0.030270 | 0.017410 |
| 20 | validation | 384 | uniform | 30.037281 | 0.983098 | 0.029816 | 0.013089 |
| 20 | validation | 384 | weighted | 30.072836 | 0.983595 | 0.029617 | 0.009123 |
| 20 | validation | 128 | base | 29.883363 | 0.982269 | 0.030585 | 0.018990 |
| 20 | validation | 128 | flip | 30.016353 | 0.984360 | 0.030251 | 0.017963 |
| 20 | validation | 128 | uniform | 30.010531 | 0.982963 | 0.029913 | 0.012963 |
| 20 | validation | 128 | weighted | 30.034784 | 0.983441 | 0.029803 | 0.009210 |
| 20 | validation | 640 | base | 29.883363 | 0.982269 | 0.030585 | 0.018990 |
| 20 | validation | 640 | flip | 30.016353 | 0.984360 | 0.030251 | 0.017963 |
| 20 | validation | 640 | uniform | 29.973084 | 0.982965 | 0.029986 | 0.013068 |
| 20 | validation | 640 | weighted | 29.993567 | 0.983411 | 0.029915 | 0.009388 |
| 20 | test | 384 | base | 30.742518 | 0.976014 | 0.029682 | 0.019061 |
| 20 | test | 384 | flip | 31.190521 | 0.979841 | 0.028534 | 0.016578 |
| 20 | test | 384 | uniform | 31.100243 | 0.977409 | 0.028033 | 0.012509 |
| 20 | test | 384 | weighted | 31.144531 | 0.977943 | 0.027638 | 0.008592 |
| 20 | test | 128 | base | 30.742518 | 0.976014 | 0.029682 | 0.019061 |
| 20 | test | 128 | flip | 31.033656 | 0.978670 | 0.028801 | 0.017334 |
| 20 | test | 128 | uniform | 31.072110 | 0.977166 | 0.028023 | 0.012638 |
| 20 | test | 128 | weighted | 31.094845 | 0.977684 | 0.027531 | 0.008802 |
| 20 | test | 640 | base | 30.742518 | 0.976014 | 0.029682 | 0.019061 |
| 20 | test | 640 | flip | 31.033656 | 0.978670 | 0.028801 | 0.017334 |
| 20 | test | 640 | uniform | 31.090002 | 0.977206 | 0.028028 | 0.012646 |
| 20 | test | 640 | weighted | 31.099878 | 0.977664 | 0.027765 | 0.008837 |
