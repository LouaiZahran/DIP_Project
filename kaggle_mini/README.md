# DehazeXL on 8KDehaze mini

Generate a private, self-contained notebook from the repo root and run it on two T4s.

```powershell
python kaggle_mini/notebook.py --owner louaizahran --output artifacts/kaggle-mini-direct
kaggle kernels push -p artifacts/kaggle-mini-direct --accelerator NvidiaTeslaT4 -t 41400
kaggle kernels logs louaizahran/dehazexl-mini-train-50-part-1 --follow
```

The notebook downloads the pinned mini archive members in order of first use with four background threads. Each original 8192×8192 image is decoded once into a full RGB memory map under /kaggle/temp (18.75 GiB total). The loader slices the original non-overlapping 1024×1024 crops on demand. No separate preparation notebook is needed.

The seed-22 Modal split uses 15 training, 2 validation and 3 test scenes with four haze levels each. This gives 3,840 training, 512 validation and 768 test pairs per epoch. The FP32 model uses the upstream decoder, RGB L1 and Adam at 0.0001. With activation checkpointing off, the dual-T4 probe fit one crop per GPU and ran out of memory at two per GPU. Two passes per update give an effective batch of four.

## Checkpoints and continuation

The target is 50 epochs. Each session stops training after approximately 9.5 hours, with extra time for evaluation and saving. Kaggle publishes files after the run ends. A hard interruption can lose unpublished progress.

Under mini-run, latest.pt stores model, Adam, RNG state and position after the first update, approximately every ten minutes and at epoch and session boundaries. Each epoch writes weights and logs validation and test PSNR/SSIM. Validation PSNR selects best.pt. TensorBoard logs and progress.json carry across sessions. Earlier epoch weights remain in the original part.

Check progress.json after the notebook completes. If fewer than 50 epochs have finished, check remaining GPU quota and launch the next part with the prior output attached.

```powershell
python kaggle_mini/notebook.py --owner louaizahran --output artifacts/kaggle-mini-part2 --part 2 --resume louaizahran/dehazexl-mini-train-50-part-1
kaggle kernels push -p artifacts/kaggle-mini-part2 --accelerator NvidiaTeslaT4 -t 41400
```

Increment the part number and previous output reference for subsequent sessions. Continuation is manual.
