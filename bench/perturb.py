"""A seeded, parameterised perturbation suite that turns clean MNIST glyphs
into something closer to what a camera sees when a finger writes in the air.

The point is not photorealism - it is *control*.  Every level is a fixed set of
numbers, every random draw comes from a seeded generator, so a figure can be
regenerated exactly.

What changes as the level rises:

* the glyph is rotated, sheared and rescaled (nobody writes perfectly upright);
* it is translated inside the frame (fingertip drift);
* the stroke gets thicker or thinner (distance from the camera);
* a thin elastic warp bends it (hand tremor);
* a little salt-and-pepper noise and blur is added (sensor + motion blur).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Level:
    index: int
    angle: float        # degrees
    shear: float
    scale: float
    shift: float        # pixels
    thickness: float    # 0 = untouched, 1 = strong dilate/erode
    jitter: float       # fraction of pixels flipped
    elastic: float      # displacement magnitude in pixels
    blur: float         # gaussian sigma

    def as_dict(self) -> dict:
        return asdict(self)


LEVELS: tuple[Level, ...] = (
    Level(0, 0.0, 0.00, 1.00, 0.0, 0.0, 0.000, 0.0, 0.0),
    Level(1, 3.0, 0.05, 0.97, 0.5, 0.2, 0.005, 0.2, 0.3),
    Level(2, 6.0, 0.10, 0.94, 1.0, 0.4, 0.010, 0.4, 0.5),
    Level(3, 9.0, 0.15, 0.90, 1.5, 0.6, 0.020, 0.6, 0.7),
    Level(4, 12.0, 0.20, 0.85, 2.0, 0.8, 0.030, 0.8, 0.9),
    Level(5, 15.0, 0.25, 0.80, 2.5, 1.0, 0.040, 1.0, 1.1),
)

SHAPE = (28, 28)


def _forward_matrix(angle: float, shear: float, scale: float) -> np.ndarray:
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float64)
    slant = np.array([[1.0, shear], [0.0, 1.0]], dtype=np.float64)
    return scale * rot @ slant


def _warp(glyph: np.ndarray, level: Level, rng: np.random.Generator) -> np.ndarray:
    img = glyph.reshape(SHAPE)
    angle = rng.uniform(-level.angle, level.angle)
    shear = rng.uniform(-level.shear, level.shear)
    scale = rng.uniform(level.scale, 1.0 / max(level.scale, 1e-6))
    forward = _forward_matrix(angle, shear, scale)
    inverse = np.linalg.inv(forward)
    center = (np.array(SHAPE, dtype=np.float64) - 1.0) / 2.0
    shift = rng.uniform(-level.shift, level.shift, size=2)
    # input = inverse @ output + offset, with the translation applied in output space
    offset = center - inverse @ (center + shift)
    return ndimage.affine_transform(
        img, inverse, offset=offset, order=1, mode="constant", cval=0.0
    )


def _thickness(img: np.ndarray, level: Level, rng: np.random.Generator) -> np.ndarray:
    """One-pixel stroke thickening or thinning.

    Earlier versions dilated by up to three pixels; on a 28x28 glyph that fills
    the whole frame and turns every digit into the same blob, which measures the
    artefact instead of the distortion. One pixel changes stroke width the way a
    camera does, without destroying the shape.
    """
    if level.thickness <= 0 or rng.random() > level.thickness:
        return img
    binary = img > 0.5
    if not binary.any():
        return img
    if rng.random() < 0.5:
        binary = ndimage.binary_dilation(binary, iterations=1)
    else:
        eroded = ndimage.binary_erosion(binary, iterations=1)
        # never let erosion delete the glyph
        if eroded.sum() >= 0.25 * binary.sum():
            binary = eroded
    return ndimage.gaussian_filter(binary.astype(np.float32), sigma=0.6)


def _elastic(img: np.ndarray, level: Level, rng: np.random.Generator) -> np.ndarray:
    if level.elastic <= 0:
        return img
    alpha = level.elastic
    sigma = 4.0
    dx = ndimage.gaussian_filter(rng.normal(0.0, 1.0, SHAPE), sigma=sigma) * alpha
    dy = ndimage.gaussian_filter(rng.normal(0.0, 1.0, SHAPE), sigma=sigma) * alpha
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float32)
    coords = np.stack([yy + dy, xx + dx])
    return ndimage.map_coordinates(img, coords, order=1, mode="constant", cval=0.0)


def _noise(img: np.ndarray, level: Level, rng: np.random.Generator) -> np.ndarray:
    if level.jitter <= 0 and level.blur <= 0:
        return img
    out = img.astype(np.float32)
    if level.blur > 0:
        out = ndimage.gaussian_filter(out, sigma=level.blur)
    if level.jitter > 0:
        mask = rng.random(SHAPE) < level.jitter
        out[mask] *= rng.uniform(0.0, 0.4, size=mask.sum()).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def perturb(glyph: np.ndarray, level: Level, seed: int) -> np.ndarray:
    """Distort one 784-vector. `seed` makes the result reproducible.

    The result is renormalised to peak 1: a camera stroke is saturated ink, and
    the product's segmentation hands the matcher a full-contrast glyph. Without
    this, resampling and blur quietly scale down the whole image, and a raw-pixel
    nearest neighbour then favours the sparsest template (the digit 1) for
    reasons that have nothing to do with shape.
    """
    if level.index == 0:
        return glyph.astype(np.float32)
    rng = np.random.default_rng(seed)
    img = _warp(glyph.astype(np.float32), level, rng)
    img = _elastic(img, level, rng)
    img = _thickness(img, level, rng)
    img = _noise(img, level, rng)
    img = np.clip(img, 0.0, 1.0)
    peak = float(img.max())
    if peak > 0:
        img = img / peak
    return img.reshape(-1).astype(np.float32)


def perturb_batch(images: np.ndarray, level: Level, seed: int) -> np.ndarray:
    """Distort a batch. Item `i` uses `seed + i`, so results are stable
    regardless of batch size."""
    if level.index == 0:
        return images.astype(np.float32)
    out = np.empty_like(images, dtype=np.float32)
    for i in range(images.shape[0]):
        out[i] = perturb(images[i], level, seed + i)
    return out


def level_table() -> list[dict]:
    return [level.as_dict() for level in LEVELS]
