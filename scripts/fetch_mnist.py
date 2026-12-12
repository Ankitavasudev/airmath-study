"""Download the MNIST test split and store it as a compact .npz.

We only need the 10k test images: the reference set used by 1-NN comes from
the AirMath repository (a 12k MNIST training subset).  Keeping the download
in one script means the study is reproducible from an empty checkout.
"""

from __future__ import annotations

import gzip
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://storage.googleapis.com/cvdf-datasets/mnist"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "mnist_test.npz"


def fetch(name: str) -> bytes:
    url = f"{BASE}/{name}"
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def parse_images(raw: bytes) -> np.ndarray:
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as fh:
        data = fh.read()
    magic, count, rows, cols = np.frombuffer(data[:16], dtype=">i4")
    if magic != 2051:
        raise ValueError(f"bad image magic {magic}")
    images = np.frombuffer(data[16:], dtype=np.uint8)
    return images.reshape(count, rows * cols)


def parse_labels(raw: bytes) -> np.ndarray:
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as fh:
        data = fh.read()
    magic, count = np.frombuffer(data[:8], dtype=">i4")
    if magic != 2049:
        raise ValueError(f"bad label magic {magic}")
    return np.frombuffer(data[8:], dtype=np.uint8).astype(np.int64)


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    images = parse_images(fetch("t10k-images-idx3-ubyte.gz"))
    labels = parse_labels(fetch("t10k-labels-idx1-ubyte.gz"))
    np.savez_compressed(OUT, images=images, labels=labels)
    print(f"wrote {OUT}  images={images.shape} labels={labels.shape}")
    print(f"size={OUT.stat().st_size / 1024:.1f} KiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
