"""Controlled image corruptions for studying detector robustness.

Each corruption takes a BGR uint8 image and a non-negative ``severity`` and
returns a new BGR uint8 image. ``severity == 0`` is always the identity
(returns an unchanged copy), so a severity sweep starting at 0 gives a clean
baseline for free.

The corruptions model the effects we care about:

* ``motion_blur``    -> motion (a moving camera/object smears the image along a
                        direction during the exposure).
* ``gaussian_blur``  -> general blur / loss of focus.
* ``brightness``     -> lighting changes (under- and over-exposure).
* ``occlusion``      -> something in front of the target hides part of it.
"""

from __future__ import annotations

import cv2
import numpy as np


def motion_blur(img: np.ndarray, severity: int, angle: float = 0.0) -> np.ndarray:
    """Linear motion blur.

    ``severity`` is the blur length in pixels (the size of the averaging
    streak). ``angle`` is the motion direction in degrees (0 = horizontal).
    """
    if severity <= 1:
        return img.copy()
    k = int(severity)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0  # horizontal streak
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def gaussian_blur(img: np.ndarray, severity: float) -> np.ndarray:
    """Isotropic Gaussian (out-of-focus) blur. ``severity`` is sigma in pixels."""
    if severity <= 0:
        return img.copy()
    return cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=float(severity))


def brightness(img: np.ndarray, severity: float) -> np.ndarray:
    """Multiplicative brightness change.

    ``severity`` is a gain factor: 1.0 is unchanged, <1 darkens, >1 brightens.
    Values are clipped to [0, 255], so large gains realistically blow out
    highlights and small gains crush shadows.
    """
    if severity == 1.0:
        return img.copy()
    out = img.astype(np.float32) * float(severity)
    return np.clip(out, 0, 255).astype(np.uint8)


def occlusion(img: np.ndarray, severity: float, box=None,
              side: str = "left", fill: int = 127) -> np.ndarray:
    """Opaque occluder covering a fraction of the target.

    ``severity`` is the fraction of the target covered (0 = identity, 1 = fully
    hidden), so it is already normalized by object size — unlike blur, whose
    severity only means something relative to how big the target is in pixels.

    ``box`` is the target as ``(x1, y1, x2, y2)``; without one the fraction is
    taken over the whole frame (a wall or pillar across the scene). ``side``
    picks which edge the occluder grows in from ("left", "right", "top",
    "bottom") or "center" for a centred band; placement is deterministic so a
    severity sweep is reproducible. ``fill`` is the occluder's grey level.
    """
    if severity <= 0:
        return img.copy()
    frac = float(min(severity, 1.0))

    h, w = img.shape[:2]
    if box is None:
        x1, y1, x2, y2 = 0, 0, w, h
    else:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return img.copy()

    if side in ("left", "right"):
        span = int(round(bw * frac))
        if span <= 0:
            return img.copy()
        ox1 = x1 if side == "left" else x2 - span
        ox1, ox2, oy1, oy2 = ox1, ox1 + span, y1, y2
    elif side in ("top", "bottom"):
        span = int(round(bh * frac))
        if span <= 0:
            return img.copy()
        oy1 = y1 if side == "top" else y2 - span
        ox1, ox2, oy1, oy2 = x1, x2, oy1, oy1 + span
    elif side == "center":
        span = int(round(bw * frac))
        if span <= 0:
            return img.copy()
        cx = (x1 + x2) // 2
        ox1, ox2, oy1, oy2 = cx - span // 2, cx - span // 2 + span, y1, y2
    else:
        raise ValueError(f"unknown side: {side!r}")

    out = img.copy()
    out[max(0, oy1):min(h, oy2), max(0, ox1):min(w, ox2)] = fill
    return out


# Severity sweeps used by the study. The first entry of each is the clean
# baseline (identity) so trends are measured against an unperturbed reference.
SWEEPS = {
    "motion_blur": {
        "fn": motion_blur,
        "severities": [1, 5, 9, 13, 17, 21, 27],  # blur length in px
        "xlabel": "Motion blur length (px)",
        "clean": 1,
    },
    "gaussian_blur": {
        "fn": gaussian_blur,
        "severities": [0, 1, 2, 3, 5, 7, 9],  # gaussian sigma in px
        "xlabel": "Gaussian blur sigma (px)",
        "clean": 0,
    },
    "brightness": {
        "fn": brightness,
        "severities": [0.2, 0.35, 0.5, 1.0, 1.6, 2.2, 3.0],  # gain factor (ascending)
        "xlabel": "Brightness gain (x)",
        "clean": 1.0,
    },
    "occlusion": {
        "fn": occlusion,
        "severities": [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9],  # fraction of target hidden
        "xlabel": "Fraction of target occluded",
        "clean": 0.0,
    },
}
