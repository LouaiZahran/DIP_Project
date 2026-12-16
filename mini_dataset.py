"""Fetch selected members from the official 8KDehaze mini ZIP."""

from io import BufferedIOBase
import os
from pathlib import Path, PurePosixPath
from random import Random
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

REVISION = "50f25a102c14ba2cc7090f5d421027643e2acdaf"
SOURCE = f"https://huggingface.co/datasets/fengyanzi/8KDehaze_mini/resolve/{REVISION}"
PART_SIZE = 1_048_576_000
ARCHIVE_SIZE = 11 * PART_SIZE + 276_682_141


class MiniArchive(BufferedIOBase):
    """Expose the byte-split ZIP as one seekable stream for zipfile."""

    def __init__(self):
        self.offset = 0

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        origin = {os.SEEK_SET: 0, os.SEEK_CUR: self.offset, os.SEEK_END: ARCHIVE_SIZE}[whence]
        position = origin + offset
        if position < 0:
            raise OSError("Seek before start of ZIP")
        self.offset = position
        return self.offset

    def read(self, size=-1):
        available = max(0, ARCHIVE_SIZE - self.offset)
        remaining = available if size < 0 else min(size, available)
        chunks = []
        while remaining:
            part, start = divmod(self.offset, PART_SIZE)
            length = min(remaining, PART_SIZE - start)
            end = start + length - 1
            request = Request(
                f"{SOURCE}/8Kdehaze_supermini.zip.{part + 1:03d}",
                headers={"Range": f"bytes={start}-{end}"},
            )
            with urlopen(request, timeout=120) as response:
                part_size = min(PART_SIZE, ARCHIVE_SIZE - part * PART_SIZE)
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{part_size}":
                    raise OSError(f"Unexpected byte range for ZIP part {part + 1}")
                content = response.read(length)
            if len(content) != length:
                raise OSError(f"Short read from ZIP part {part + 1}")
            chunks.append(content)
            self.offset += length
            remaining -= length
        return b"".join(chunks)


def stage_pairs(root: Path, limit: int, seed: int) -> list[tuple[str, str]]:
    with MiniArchive() as stream, ZipFile(stream) as archive:
        members = {PurePosixPath(name) for name in archive.namelist()}
        folders = ("cloud_L1", "cloud_L2", "cloud_L3", "cloud_L4")
        scenes = sorted(
            path for path in members
            if path.parent.name == "clear" and path.suffix == ".png"
            and all(path.parent.parent / folder / path.name in members for folder in folders)
        )
        if not 1 <= limit <= len(scenes) * len(folders):
            raise ValueError(f"Mini subset must contain between 1 and {len(scenes) * len(folders)} pairs")
        scene_order = Random(seed).sample(scenes, min(limit, len(scenes)))
        pairs = []
        for index in range(limit):
            reuse, scene = divmod(index, len(scene_order))
            clear = scene_order[scene]
            haze_level = folders[(scene + reuse) % len(folders)]
            hazy = clear.parent.parent / haze_level / clear.name
            for member in (hazy, clear):
                destination = root / member
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                        temporary = Path(output.name)
                        try:
                            with archive.open(str(member)) as source:
                                shutil.copyfileobj(source, output, length=64 * 1024 * 1024)
                            output.close()
                            os.replace(temporary, destination)
                        finally:
                            temporary.unlink(missing_ok=True)
                    print(f"Staged {member}", flush=True)
            pairs.append((str(hazy), str(clear)))
        return pairs
