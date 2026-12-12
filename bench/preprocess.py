"""Preprocessing conditions.

The product's current pipeline is `base` (the same crop -> scale -> centre ->
centre-of-gravity shift AirMath ships).  Each condition adds one step, so the
ablation can say *which* step earns its keep instead of "some preprocessing
helped".

    P0  base
    P1  base + deskew
    P2  base + deskew + stroke-thickness normalisation
    P3  base + deskew + stroke-thickness normalisation + median denoise
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

SHAPE = (28, 28)
FIELD = 20.0


def _resize(img: np.ndarray, height: int, width: int) -> np.ndarray:
    yy = np.linspace(0.0, img.shape[0] - 1, height)
    xx = np.linspace(0.0, img.shape[1] - 1, width)
    coords = np.stack(np.meshgrid(yy, xx, indexing="ij"))
    return ndimage.map_coordinates(img, coords, order=1, mode="constant", cval=0.0)


def _cog_shift(img: np.ndarray) -> np.ndarray:
    total = float(img.sum())
    if total <= 0:
        return img
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float64)
    cy = float((img * yy).sum() / total)
    cx = float((img * xx).sum() / total)
    dy = int(round((SHAPE[0] - 1) / 2.0 - cy))
    dx = int(round((SHAPE[1] - 1) / 2.0 - cx))
    return ndimage.shift(img, (dy, dx), order=1, mode="constant", cval=0.0)


def base(glyph: np.ndarray) -> np.ndarray:
    """Crop to ink, scale the longest side to 20 px, centre, CoG-shift."""
    img = np.asarray(glyph, dtype=np.float32).reshape(SHAPE)
    mask = img > 0.05
    if not mask.any():
        return np.zeros(SHAPE, dtype=np.float32)
    ys, xs = np.nonzero(mask)
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    scale = FIELD / max(h, w)
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    small = _resize(crop, nh, nw)
    out = np.zeros(SHAPE, dtype=np.float32)
    y0 = (SHAPE[0] - nh) // 2
    x0 = (SHAPE[1] - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = small
    return _cog_shift(out)


def _shear(img: np.ndarray, factor: float) -> np.ndarray:
    center = (np.array(SHAPE, dtype=np.float64) - 1.0) / 2.0
    forward = np.array([[1.0, 0.0], [factor, 1.0]])
    inverse = np.linalg.inv(forward)
    offset = center - inverse @ center
    return ndimage.affine_transform(
        img, inverse, offset=offset, order=1, mode="constant", cval=0.0
    )


def deskew(img: np.ndarray) -> np.ndarray:
    """Remove the dominant slant using second central moments."""
    total = float(img.sum())
    if total <= 0:
        return img
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float64)
    cy = float((img * yy).sum() / total)
    cx = float((img * xx).sum() / total)
    mu11 = float((img * (xx - cx) * (yy - cy)).sum() / total)
    mu02 = float((img * (yy - cy) ** 2).sum() / total)
    if mu02 <= 1e-9:
        return img
    return _shear(img, -mu11 / mu02)


def _thin(binary: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning, vectorised. Turns a stroke into a 1-pixel spine."""
    img = binary.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            padded = np.pad(img, 1)
            p2 = padded[0:-2, 1:-1]
            p3 = padded[0:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, 0:-2]
            p8 = padded[1:-1, 0:-2]
            p9 = padded[0:-2, 0:-2]
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            transitions = sum(
                ((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8)
                for i in range(8)
            )
            core = (img == 1) & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1)
            if step == 0:
                remove = core & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                remove = core & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            return img.astype(bool)


def thickness_normalise(img: np.ndarray) -> np.ndarray:
    """Skeletonise then dilate once, so every writer has a 2 px stroke."""
    binary = img > 0.5
    if not binary.any():
        return img
    spine = _thin(binary)
    if not spine.any():
        return img
    thick = ndimage.binary_dilation(spine, iterations=1)
    return ndimage.gaussian_filter(thick.astype(np.float32), sigma=0.6)


def denoise(img: np.ndarray) -> np.ndarray:
    return ndimage.median_filter(img, size=3)


def pipeline(glyph: np.ndarray) -> dict[str, np.ndarray]:
    """Return all four conditions for one glyph, sharing the expensive steps."""
    p0 = base(glyph)
    p1 = deskew(p0)
    p2 = thickness_normalise(p1)
    p3 = denoise(p2)
    return {"P0": p0, "P1": p1, "P2": p2, "P3": p3}


def pipeline_batch(images: np.ndarray) -> dict[str, np.ndarray]:
    out = {k: np.empty((images.shape[0], 784), dtype=np.float32) for k in ("P0", "P1", "P2", "P3")}
    for i in range(images.shape[0]):
        for key, value in pipeline(images[i]).items():
            out[key][i] = value.reshape(-1)
    return out
