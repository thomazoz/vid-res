"""Shared OTB loading helpers.

The sequences are not quite uniform: separators in the annotation files vary
between commas, tabs and spaces, and a few sequences ship their ground truth
under numbered names (``groundtruth_rect.1.txt``) instead of the usual single
file — sometimes with the unused variant left empty. ``gt_path`` resolves all
of that so callers can just ask for a sequence's boxes.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

OTB_DIR = Path("ds/OTB-dataset/OTB_downloads")
CATALOG = Path("dataset_catalog.csv")


def gt_path(seq_dir: Path):
    """The ground-truth file for a sequence, or None if it has none.

    Prefers the plain ``groundtruth_rect.txt``; otherwise falls back to the
    largest non-empty numbered variant (Human4 ships an empty ``.1`` next to a
    populated ``.2``, so "first" would be the wrong pick).
    """
    plain = seq_dir / "groundtruth_rect.txt"
    if plain.exists() and plain.stat().st_size > 0:
        return plain
    numbered = [p for p in sorted(seq_dir.glob("groundtruth_rect.*.txt"))
                if p.stat().st_size > 0]
    return max(numbered, key=lambda p: p.stat().st_size) if numbered else None


def load_gt(seq_dir: Path):
    """Ground-truth boxes as (x1, y1, x2, y2). Empty if the sequence has none."""
    path = gt_path(seq_dir)
    if path is None:
        return []
    boxes = []
    with open(path) as f:
        for line in f:
            parts = [p for p in re.split(r"[,\s]+", line.strip()) if p]
            if len(parts) < 4:
                continue
            x, y, w, h = (float(p) for p in parts[:4])
            boxes.append((x, y, x + w, y + h))
    return boxes


def has_sequence(seq_dir: Path):
    return (seq_dir / "img").exists() and gt_path(seq_dir) is not None


def load_catalog(path: Path = CATALOG):
    rows = {}
    if path.exists():
        with open(path) as f:
            for r in csv.DictReader(f):
                rows[r["sequence"]] = r
    return rows


def iou_boxes(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0
