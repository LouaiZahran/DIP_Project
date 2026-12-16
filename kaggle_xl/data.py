"""Paired inputs from the published 8KDehaze nested ZIPs or mounted files."""

import bisect
import io
import random
import re
import struct
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image

REVISION = "473277eb06133c90e27f42d32a0f03c5a50e7f45"
DATASET = "CastleChen339/8KDehaze"
LEVELS = ["cloud_L1", "cloud_L2", "cloud_L3", "cloud_L4"]


def fetch(url, start, length):
    end = start + length - 1
    for attempt in range(4):
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                              stream=True, timeout=(10, 45)) as response:
                if response.status_code != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-{end}/"):
                    raise IOError(f"Range request failed with HTTP {response.status_code}")
                data = response.content
                if len(data) != length:
                    raise IOError("Incomplete archive range")
                return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


class ArchiveTail(io.BytesIO):
    """Expose the cached central directory at its original ZIP64 offsets."""

    def __init__(self, tail, length):
        super().__init__(tail)
        self.origin = length - len(tail)

    def tell(self):
        return super().tell() + self.origin

    def seek(self, offset, whence=0):
        if whence == 0:
            offset -= self.origin
        return super().seek(offset, whence) + self.origin


class Archive:
    """The outer multipart ZIP stores one uncompressed ZIP64 file."""

    def __init__(self, folder):
        listing = requests.get(
            f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}/{folder}", timeout=30
        )
        listing.raise_for_status()
        parts = sorted(listing.json(), key=lambda x: x["path"])
        self.ends = []
        self.urls = []
        total = 0
        for part in parts:
            total += part["size"]
            self.ends.append(total)
            self.urls.append(f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{part['path']}")
        header = self.read(0, 128)
        if header[4:8] != b"PK\x03\x04" or header[12:14] != b"\0\0":
            raise ValueError("Expected a stored inner ZIP")
        name_len, extra_len = struct.unpack_from("<HH", header, 30)
        self.base = 34 + name_len + extra_len
        length = struct.unpack_from("<Q", header, 34 + name_len + 4)[0]
        tail = self.read(self.base + length - 600000, 600000)
        if tail[-22:-18] != b"PK\x05\x06":
            raise ValueError("Invalid ZIP64 trailer")
        with zipfile.ZipFile(ArchiveTail(tail, length)) as archive:
            self.members = {}
            for entry in archive.infolist():
                if entry.filename.lower().endswith(".png"):
                    name = Path(entry.filename).name
                    offset = self.base + entry.header_offset
                    self.members[name] = (offset, entry)

    def read(self, start, size):
        blocks = []
        while size:
            index = bisect.bisect_right(self.ends, start)
            local = start - (self.ends[index - 1] if index else 0)
            count = min(size, self.ends[index] - start)
            blocks.append(fetch(self.urls[index], local, count))
            size -= count
            start += count
        return b"".join(blocks)

    def image(self, name):
        import zlib

        offset, entry = self.members[name]
        data = self.read(offset, entry.compress_size + 30 + len(entry.filename.encode()) + 128)
        if data[:4] != b"PK\x03\x04":
            raise ValueError(f"Bad ZIP offset for {name}")
        start = 30 + sum(struct.unpack_from("<HH", data, 26))
        payload = memoryview(data)[start:start + entry.compress_size]
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(payload, -15)
        if zlib.crc32(payload) != entry.CRC:
            raise ValueError(f"Invalid CRC for {name}")
        return io.BytesIO(payload)


def eight_k(root, paper_count):
    folders = ["clear", *LEVELS]
    if root:
        sources = {folder: {p.name: p for p in (root / folder).glob("*.png")} for folder in folders}
        names = sorted(sources["clear"])
        if any(sorted(items) != names for items in sources.values()):
            raise ValueError("Unmatched PNG names in 8KDehaze folders")
    else:
        with ThreadPoolExecutor(5) as pool:
            sources = dict(zip(folders, pool.map(Archive, folders)))
        names = sorted(sources["clear"].members)
        if any(sorted(a.members) != names for a in sources.values()):
            raise ValueError("Unmatched archive contents")
    if len(names) < 2500:
        raise ValueError(f"Expected the full dataset, found {len(names)} scenes")
    order = torch.randperm(len(names), generator=torch.Generator().manual_seed(22)).tolist()
    scenes = [names[i] for i in order]
    train = scenes[250:2500] if paper_count else scenes[250:]
    def pairs(group):
        return [(name, level) for name in group for level in LEVELS]

    validation = [(scenes[2500 + i], level) for i, level in enumerate(LEVELS)] if paper_count else []
    return sources, pairs(train), pairs(scenes[:250]), validation


def benchmark(root, dataset):
    def index(folder):
        files = {}
        for path in sorted((root / folder).rglob("*")):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            key = re.sub(r"_(gt|hazy|clear)$", "", path.stem.lower())
            if key in files:
                raise ValueError(f"Ambiguous pair: {path}")
            files[key] = path
        return files

    hazy, clear = index("hazy"), index("gt")
    count = {"4kid": 500, "ohaze": 5}[dataset]
    if hazy.keys() != clear.keys() or len(hazy) < count:
        raise ValueError(f"Expected matching hazy/ and gt/ files, found {len(hazy)} and {len(clear)}")
    keys = random.Random(22).sample(sorted(hazy), count)
    return [(hazy[key], clear[key]) for key in keys]


def load_pair(sources, pair, seed=None):
    name, level = pair
    if sources:
        paths = []
        for folder in (level, "clear"):
            source = sources[folder]
            paths.append(source.image(name) if isinstance(source, Archive) else source[name])
    else:
        paths = pair
    rng = random.Random(seed)
    rotation = rng.randrange(4)
    result = []
    shape = None
    for path in paths:
        with Image.open(path) as image:
            if shape is None:
                shape = image.size
                if sources and shape != (8192, 8192):
                    raise ValueError(f"Unexpected 8K dimensions: {shape}")
                if seed is not None:
                    x, y = [rng.randrange(side - 2048 + 1) for side in shape]
            if image.size != shape:
                raise ValueError(f"Unaligned pair: {pair}")
            if seed is not None:
                image = image.crop((x, y, x + 2048, y + 2048)).rotate(90 * rotation)
            result.append(torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1))
    return result
