"""Pinned standalone model with memory-bounded execution for Kaggle GPUs."""

import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from einops import rearrange
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

REVISION = "a15fad4371ffe796e67f1c23195840298de0fd8d"


def build_model(training, activation_checkpointing=True):
    root = Path(tempfile.mkdtemp(prefix="xl-source-"))
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "fetch", "-q", "--depth=1",
                    "https://github.com/CastleChen339/DehazeXL.git", REVISION], cwd=root, check=True)
    subprocess.run(["git", "checkout", "FETCH_HEAD", "--", "models/DehazeXL"], cwd=root, check=True)
    utils = root / "models/DehazeXL/context_encoders/hyper_attn/attention/utils.py"
    source = utils.read_text()
    # The pinned FP32 branch uses native torch attention.
    utils.write_text(source.replace("from flash_attn import flash_attn_func as flash_attn_func_cuda",
                                    "flash_attn_func_cuda = None"))
    sys.path.insert(0, str(root))
    from models.DehazeXL.decoders.decoder import DehazeXL

    model = DehazeXL()
    if training:
        model.batch_size = model.decoder.batch_size = 4
        if activation_checkpointing:
            # Each replica must checkpoint its own submodule on its own GPU.
            model.encoder = checkpoint_wrapper(model.encoder)
            model.bottleneck = checkpoint_wrapper(model.bottleneck)
            for index, layer in enumerate(model.decoder.layers_up):
                model.decoder.layers_up[index] = checkpoint_wrapper(layer)
    return model


@torch.inference_mode()
def restore(model, image, chunk=8):
    """Keep skip features on CPU, preserving one global bottleneck per image."""
    _, height, width = image.shape
    side = ((max(height, width) + 255) // 256) * 256
    regions = side // 256
    padded = torch.nn.functional.pad(image.float()[None].div_(255),
                                     (0, side - width, 0, side - height), mode="replicate")
    device = next(model.parameters()).device
    patches = model.nested_tokenization(padded)
    skips = []
    for start in range(0, len(patches), chunk):
        features = model.encoder(patches[start:start + chunk].to(device))
        if not skips:
            skips = [torch.empty((len(patches), *f.shape[1:]), dtype=f.dtype) for f in features]
        for buffer, feature in zip(skips, features):
            buffer[start:start + len(feature)].copy_(feature)
    tokens = rearrange(skips[-1], "(h w) c a b -> 1 c (h a) (w b)", h=regions)
    context = model.bottleneck([tokens.to(device)])
    context = rearrange(context, "1 c (h a) (w b) -> (h w) (a b) c", h=regions, w=regions)
    decoder = model.decoder
    for start in range(0, len(patches), chunk):
        batch = slice(start, start + chunk)
        x = context[batch]
        for layer, skip in zip(decoder.layers_up, reversed(skips), strict=True):
            local = rearrange(skip[batch].to(device), "n c h w -> n (h w) c")
            x = layer(torch.cat((x, local), dim=-1))
        x = decoder.up_x2(x)
        residual = decoder.output(rearrange(x, "n (h w) c -> n c h w", h=256))
        if not residual.isfinite().all():
            raise FloatingPointError("Nonfinite full-image prediction")
        patches[batch] += residual.cpu()
    output = rearrange(patches, "(h w) c a b -> c (h a) (w b)", h=regions)
    return output[:, :height, :width].clamp_(0, 1).mul_(255).round_().byte()
