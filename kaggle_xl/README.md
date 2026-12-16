# DehazeXL on Kaggle

Import **DehazeXL.ipynb** with Kaggle's **Import Notebook** command. Enable Internet and a GPU.
The notebook embeds the three Python scripts and fetches the pinned upstream model. To rebuild it
after editing the scripts, run `python kaggle_xl/notebook.py` locally.

## First session

1. Check the remaining GPU allowance and the session timer in Kaggle. Set `MINUTES_LEFT` to the
   smaller number of minutes. Kaggle documents a 12-hour GPU session and 20 GB of saved output.
   The notebook subtracts setup time and reserves 30 minutes for shutdown and uploading.
   Weekly availability varies. This is a manual budget and does not query the account.
2. For recovery from an unexpected reset, create a dedicated **private dataset** on Hugging Face.
   Give a fine-grained write token for that dataset to Kaggle Secrets as `HF_TOKEN` and grant
   the notebook access. Set `BACKUP` to the dataset ID, such as `owner/dehazexl-training`.
   Never paste the token into a cell. Run one writer at a time. The first update, hourly
   snapshots and the end of a session upload a roughly 1.5 GB training state plus logs.
   Monitor storage and transfer allowance, since prior revisions can consume storage.
3. Set `FIRST_RUN=True`, `MODE="train"`, and leave `ROOT` empty to stream from the full
   [release](https://huggingface.co/datasets/CastleChen339/8KDehaze). Use `MAX_UPDATES=1`
   to check GPU memory, data access, and the first backup. Check for the durable backup
   message. Use `MAX_UPDATES=0` for subsequent time-bounded sessions.
4. Set `FIRST_RUN=False` for continuation. Start a new saved run with the same backup ID.
   With no backup, use **Save & Run All**, wait for success, attach the previous notebook's
   output as a Kaggle input, and point `PREVIOUS` to its `dehazexl` folder containing
   `latest.pt`. Use this setting only when importing into an empty output directory.
   A hard interruption can discard the whole unsaved Kaggle session. With remote backups,
   recovery starts from the most recent successful upload.

The local checkpoint is replaced atomically after the first update, every 10 minutes at an
update boundary, every epoch and on orderly exit. It includes weights, Adam moments, cosine
schedule, CPU and CUDA RNG state, partial epoch loss and update index. The index determines
the shuffled sample order, crop and rotation. Keep the same schedule length and split when
resuming. When space permits, the notebook also retains full checkpoints under
`dehazexl/milestones/` every 100 updates and at epoch boundaries. These stay in the
completed notebook's Output tab. Only the rolling checkpoint, metadata and logs carry
forward into the next run. Kaggle publishes files when the session completes successfully.

## Experiment design

The [paper](https://arxiv.org/html/2504.09621#S4.SS2) and
[supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Chen_Tokenize_Image_Patches_CVPR_2025_supplemental.pdf)
guide the settings. Train from scratch with Adam, RGB L1, LR 0.001, cosine annealing to
0.000001, 2048-square aligned random crops and right-angle rotations. The minimum LR is
from the [public training script](https://github.com/CastleChen339/DehazeXL/blob/a15fad4371ffe796e67f1c23195840298de0fd8d/train.py).
The paper takes precedence over that script's AdamW and extra frequency loss. FP32, activation
recomputation and two T4 GPUs support a global batch of 14. Seven crops run on each
GPU in a single backward pass. The final shorter batch includes all remaining pairs.
The Kaggle probe used synthetic crops and Adam moments, with 0.75 GiB of reserved
headroom per GPU. It passed at 14 and ran out of memory at 16. Use an even BATCH.
For the 9,000-pair split this gives 643 updates per complete epoch. Checkpoint
resumption tracks pairs already processed, including when moving from batch 2 to 14.
Set PREVIOUS to `"auto"` with exactly one previous training output mounted under
`/kaggle/input`. Use the same paper-count and schedule settings throughout.
The 500-epoch schedule continues across sessions. A short run uses only its early part.

The pinned archives contain 2,673 clear scenes with four haze variants each. Sorted scene names
are permuted using PyTorch seed 22. The first 250 scenes supply 1,000 test pairs. All 2,423
remaining scenes supply 9,692 train pairs (693 updates/epoch at batch 14). `PAPER_COUNT=True` uses 2,250
training scenes and sets aside 173 others for 9,000 train pairs (643 updates/epoch at batch 14).
This is the notebook default. Four of the extra scenes provide one fixed 2048-square
validation crop each, with one example from each haze level. The notebook prints and logs
mean RGB PSNR and SSIM at session start, updates 1 and 10, and every 100 updates thereafter.
These small-sample metrics track progress independently of the full-resolution test split.
The all-pairs option has no spare validation scenes and disables this periodic check.
Both splits prevent scene overlap. The paper's exact membership is unknown. This enumerates
all four variants per scene, while the public loader randomly selects one per visit.

Streaming downloads two compressed full PNGs per pair before cropping. With a typical pair
around 260 MB, a full epoch can transfer about 2.5 TB. Network speed and repository throttling
may dominate GPU time. A mounted collection under `ROOT/{clear,cloud_L1,cloud_L2,cloud_L3,cloud_L4}`
with matching PNG names bypasses the downloads. Use the same source throughout a run.

## Evaluation and logs

Run each evaluation mode in a separate session using the same backup or previous output.
Keep the training split setting. Each evaluation resumes from a per-image JSON report for
the checkpoint step. Check `complete` before citing the mean. The reported RGB PSNR and
SSIM use rounded 8-bit output with scikit-image. Inference keeps skip features on CPU and
passes all patch tokens through the global bottleneck together. Rectangles are edge-padded to
a square multiple of 256 and cropped back before scoring.

| MODE | Input | Test set |
|---|---|---|
| `8k` | Same 8K source as training | 1,000 held-out pairs at 8192 × 8192 |
| `4kid` | [4KID Daytime](https://github.com/zzr-idam/4KDehazing) mounted at ROOT | 500 pairs |
| `ohaze` | [O-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/) mounted at ROOT | 5 pairs |

Use `ROOT/hazy` and `ROOT/gt` with matched filenames for the two external datasets. Suffixes
like `_hazy` and `_GT` are removed for matching. Supply the selected test files or the full
collection for a seed-22 sample. Keep paths stable between sessions. These are cross-dataset
evaluations of the 8K-trained model. The paper also trained on the other datasets.

Retrieve `/kaggle/working/dehazexl` and run `tensorboard --logdir dehazexl/logs`.
Training scalars include step L1, epoch L1, learning rate and gradient norm. Evaluation logs
include per-pair scores and completed means by checkpoint step. Keep the JSON files alongside
the event logs for split membership, progress and per-image results.

[Kaggle notebook limits and saved outputs](https://www.kaggle.com/docs/notebooks)
