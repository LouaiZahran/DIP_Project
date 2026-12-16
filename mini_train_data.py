"""Prepare shared, scene-disjoint 1024-pixel tiles from 8KDehaze mini."""

from functools import lru_cache
import json
from pathlib import Path
from random import Random

from mini_dataset import REVISION

TILE_SIZE = 1024
TILES_PER_IMAGE = 64
LEVELS = ("cloud_L1", "cloud_L2", "cloud_L3", "cloud_L4")
SOURCE = Path("/cache/8kdehaze-mini") / REVISION / "8Kdehaze_supermini"
TILE_ROOT = Path("/cache/8kdehaze-tiles") / REVISION / str(TILE_SIZE)
SPLIT_SEED = 22


def prepare_tiles() -> dict:
    import numpy as np
    from PIL import Image

    scenes = sorted(path.stem for path in (SOURCE / "clear").glob("*.png"))
    if len(scenes) != 20:
        raise ValueError(f"Expected 20 clear scenes, found {len(scenes)}")
    folders = ("clear", *LEVELS)
    for folder in folders:
        if {path.stem for path in (SOURCE / folder).glob("*.png")} != set(scenes):
            raise ValueError(f"Dataset cache is incomplete in {folder}")

    order = Random(SPLIT_SEED).sample(scenes, len(scenes))
    splits = {"train": order[:15], "validation": order[15:17], "test": order[17:]}
    for scene in scenes:
        prepared = False
        for folder in folders:
            destination = TILE_ROOT / folder / f"{scene}.npy"
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(SOURCE / folder / f"{scene}.png") as source:
                if source.size != (8192, 8192):
                    raise ValueError(f"Expected 8192 × 8192 for {folder}/{scene}: {source.size}")
                array = np.asarray(source.convert("RGB"))
            tiles = array.reshape(8, TILE_SIZE, 8, TILE_SIZE, 3).transpose(0, 2, 4, 1, 3)
            temporary = destination.with_suffix(".tmp")
            with temporary.open("wb") as output:
                np.save(output, np.ascontiguousarray(tiles).reshape(64, 3, TILE_SIZE, TILE_SIZE))
            temporary.replace(destination)
            prepared = True
        if prepared:
            print(f"Tiled {scene} at all four haze levels", flush=True)

    manifest = {
        "dataset_revision": REVISION,
        "seed": SPLIT_SEED,
        "tile_size": TILE_SIZE,
        "levels": list(LEVELS),
        "scenes": splits,
        "paired_tiles": {split: len(items) * len(LEVELS) * TILES_PER_IMAGE for split, items in splits.items()},
    }
    temporary = TILE_ROOT / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(TILE_ROOT / "manifest.json")
    return manifest


@lru_cache(maxsize=100)
def open_tiles(folder: str, scene: str):
    import numpy as np

    return np.load(TILE_ROOT / folder / f"{scene}.npy", mmap_mode="r", allow_pickle=False)


class PairedTiles:
    def __init__(self, scenes: list[str]):
        self.scenes = scenes

    def __len__(self):
        return len(self.scenes) * len(LEVELS) * TILES_PER_IMAGE

    def __getitem__(self, index):
        scene, level_and_tile = divmod(index, len(LEVELS) * TILES_PER_IMAGE)
        level, tile = divmod(level_and_tile, TILES_PER_IMAGE)
        name = self.scenes[scene]
        return (
            open_tiles(LEVELS[level], name)[tile].copy(),
            open_tiles("clear", name)[tile].copy(),
            scene,
            level,
        )
