"""Fetch original mini PNGs in training order and decode each full image once."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import local
from time import sleep
from zipfile import ZipFile

import numpy as np
from PIL import Image
from mini_dataset import MiniArchive

# Scene IDs from the original Modal seed-22 experiment.
SCENES = {
    "train": [
        "185725_nw_0",
        "19tch225265_sw_0",
        "048-078_0",
        "m_2408002_sw_17_030_20230301_0",
        "18s18e28_c50y15_0",
        "62772020_0",
        "095740_ne_0",
        "m_2408122_sw_17_030_20230116_0",
        "3299_12_2_20150118_0",
        "m_2408113_se_17_030_20230116_2",
        "kp_rgb_2016-13-18_0",
        "16s14e09_c50y15_0",
        "m_2508030_se_17_030_20230111_2",
        "m_2508010_ne_17_030_20230111_2",
        "16002380pas_0"
    ],
    "validation": [
        "m_2508018_ne_17_030_20230111_0",
        "3000_54_4_20150329_0"
    ],
    "test": [
        "945695_sw_0",
        "2697_03_2_20160122_0",
        "19tcg135890_nw_0"
    ]
}
LEVELS = ("cloud_L1", "cloud_L2", "cloud_L3", "cloud_L4")
_thread = local()


def fetch(key, root):
    folder, scene = key
    path = root / f"{folder}-{scene}.npy"
    for attempt in range(5):
        try:
            if not hasattr(_thread, "archive"):
                _thread.archive = ZipFile(MiniArchive())
            content = _thread.archive.read(f"8Kdehaze_supermini/{folder}/{scene}.png")
            break
        except OSError as exc:
            if attempt == 4:
                raise
            print(f"Retrying {key}: {type(exc).__name__}", flush=True)
            sleep(2 ** attempt)
    with Image.open(BytesIO(content)) as im:
        if im.size != (8192, 8192):
            raise ValueError(f"Wrong size for {key}: {im.size}")
        np.save(path, np.asarray(im.convert("RGB")))
    return np.load(path, mmap_mode="r")


def keys(scenes, index):
    scene, rest = divmod(index, 256)
    return (LEVELS[rest // 64], scenes[scene]), ("clear", scenes[scene])


def preload(order, root):
    root.mkdir(parents=True, exist_ok=True)
    pool = ThreadPoolExecutor(max_workers=4)
    images = {}
    for split, indices in (("train", order), ("train", range(3840)),
                           ("validation", range(512)), ("test", range(768))):
        for index in indices:
            for key in keys(SCENES[split], index):
                if key not in images:
                    images[key] = pool.submit(fetch, key, root)
    pool.shutdown(wait=False)
    return images


def crop(image, index):
    row, col = divmod(index % 64, 8)
    y, x = row * 1024, col * 1024
    return image[y:y+1024, x:x+1024].transpose(2, 0, 1).copy()
