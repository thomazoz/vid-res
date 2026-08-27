"""Target-centric degradation sweep: one condition at a time, per-frame results.

This is the backbone measurement for the privacy question. Unlike
``failure_sweep.py`` (which scores every object in the frame against the
model's own clean detections), this script scores exactly one thing: **the
annotated target**, against the OTB ground-truth box, on every frame.

That change buys three things the aggregate sweep cannot give:

1. **Object size in pixels** is known on every frame, so blur severity can be
   normalized by target size (a 15 px kernel is nothing on a 300 px target and
   fatal on a 30 px one).
2. **Per-frame, per-trial rows** instead of per-sequence means.
3. **Unthresholded confidence on the target.** Detection runs once per frame at
   a near-zero floor and every confidence threshold is derived offline. So
   "the detector stops reporting rather than inventing" can be checked instead
   of assumed: if the signal is still there below the cutoff, it did not stop
   reporting, we just stopped listening.

One detector, held fixed (yolo11n), evaluated under four conditions. Matching
is class-agnostic (IoU against the GT box); the class the detector *did* assign
is recorded separately, so vocabulary failures stay visible.

Output: target_sweep_out/per_frame.csv (one row per sequence x frame x
condition x severity).

Usage:
    python3 target_sweep.py                          # all sequences
    python3 target_sweep.py --seqs Basketball Car1   # subset
    python3 target_sweep.py --stride 5               # sample every 5th frame
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from corruptions import motion_blur, gaussian_blur, brightness, occlusion

# -- config -------------------------------------------------------------------
OTB_DIR = Path("ds/OTB-dataset/OTB_downloads")
CATALOG = Path("dataset_catalog.csv")
OUT_DIR = Path("target_sweep_out")
MODEL = "yolo11n.pt"
STRIDE = 5
BATCH = 16

# Detect once at a near-zero floor and derive every confidence threshold
# offline. This is what makes the below-cutoff analysis possible at all.
CONF_FLOOR = 0.001
IOU_HIT = 0.5      # a detection "covers" the target at IoU >= this
TOP_CONFS = 10     # how many per-frame detection confidences to keep

DEVICE = "cpu"

CONDITIONS = {
    "motion_blur":   [0, 3, 7, 11, 15, 19, 25, 31],          # kernel px
    "gaussian_blur": [0, 1, 2, 3, 5, 7, 9, 12],              # sigma px
    "brightness":    [1.0, 0.7, 0.5, 0.35, 0.2,              # darkening
                      1.3, 1.6, 2.0, 2.5, 3.0],              # brightening
    "occlusion":     [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0],  # fraction hidden
}
CLEAN_LEVEL = {"motion_blur": 0, "gaussian_blur": 0,
               "brightness": 1.0, "occlusion": 0.0}
CORRUPTION_FN = {
    "motion_blur": motion_blur,
    "gaussian_blur": gaussian_blur,
    "brightness": brightness,
    "occlusion": occlusion,
}
# Conditions whose severity is a pixel length and therefore only means
# something relative to how big the target is.
PIXEL_SCALED = {"motion_blur", "gaussian_blur"}


def auto_device(pref=None):
    """Resolve the inference device: honour an explicit choice, else prefer
    Apple MPS when available, else fall back to CPU."""
    if pref and pref != "auto":
        return pref
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# -- data ---------------------------------------------------------------------

def load_catalog():
    rows = {}
    if CATALOG.exists():
        with open(CATALOG) as f:
            for r in csv.DictReader(f):
                rows[r["sequence"]] = r
    return rows


def load_gt(seq_dir: Path):
    """OTB groundtruth_rect.txt -> list of (x1, y1, x2, y2). Separators vary
    between sequences (comma, tab, spaces), so split on any of them."""
    boxes = []
    with open(seq_dir / "groundtruth_rect.txt") as f:
        for line in f:
            parts = [p for p in re.split(r"[,\s]+", line.strip()) if p]
            if len(parts) < 4:
                continue
            x, y, w, h = (float(p) for p in parts[:4])
            boxes.append((x, y, x + w, y + h))
    return boxes


def iou_boxes(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# -- sweep --------------------------------------------------------------------

def score_frame(result, gt_box, names):
    """Everything we can say about the target on one frame, before any
    confidence threshold is applied."""
    best_iou, best_conf, best_cls = 0.0, 0.0, ""
    target_conf = 0.0          # conf of the best box that actually covers the target
    confs = []
    if result.boxes is not None and len(result.boxes):
        xyxy = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        cf = result.boxes.conf.cpu().numpy()
        confs = sorted((float(c) for c in cf), reverse=True)
        for box, c, k in zip(xyxy, cf, cls):
            i = iou_boxes(box, gt_box)
            if i > best_iou:
                best_iou, best_conf, best_cls = i, float(c), names.get(int(k), str(k))
            if i >= IOU_HIT and float(c) > target_conf:
                target_conf = float(c)
    return {
        "best_iou": round(best_iou, 4),
        "best_conf": round(best_conf, 4),
        "best_cls": best_cls,
        "target_conf": round(target_conf, 4),
        "n_dets": len(confs),
        "det_confs": ";".join(f"{c:.3f}" for c in confs[:TOP_CONFS]),
    }


def run_sequence(model, seq_name, seq_dir, meta, stride, writer):
    files = sorted((seq_dir / "img").iterdir())
    gt = load_gt(seq_dir)
    n = min(len(files), len(gt))
    idxs = list(range(0, n, stride))
    if not idxs:
        return 0

    frames = [cv2.imread(str(files[i])) for i in idxs]
    keep = [(i, f, gt[i]) for i, f in zip(idxs, frames) if f is not None]
    if not keep:
        return 0
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))

    written = 0
    for condition, levels in CONDITIONS.items():
        for severity in levels:
            is_clean = (severity == CLEAN_LEVEL[condition])
            imgs = []
            for _, f, box in keep:
                if is_clean:
                    imgs.append(f)
                elif condition == "occlusion":
                    # occlusion is applied to the target, not the whole frame
                    imgs.append(occlusion(f, severity, box=box))
                else:
                    imgs.append(CORRUPTION_FN[condition](f, severity))

            rows = []
            for s in range(0, len(imgs), BATCH):
                chunk = imgs[s:s+BATCH]
                res = model.predict(chunk, conf=CONF_FLOOR, verbose=False,
                                    device=DEVICE)
                for r, (fi, _, box) in zip(res, keep[s:s+BATCH]):
                    w, h = box[2]-box[0], box[3]-box[1]
                    size_px = math.sqrt(max(w * h, 0.0))
                    sev_norm = (severity / size_px
                                if condition in PIXEL_SCALED and size_px > 0
                                else (severity if condition == "occlusion" else ""))
                    row = {
                        "sequence": seq_name,
                        "object_type": meta.get("object_type", ""),
                        "object_category": meta.get("object_category", ""),
                        "primary_challenge": meta.get("primary_challenge", ""),
                        "difficulty": meta.get("difficulty", ""),
                        "frame": fi,
                        "condition": condition,
                        "severity": severity,
                        "is_clean": int(is_clean),
                        "target_w": round(w, 1),
                        "target_h": round(h, 1),
                        "target_size_px": round(size_px, 2),
                        "sev_norm": (round(sev_norm, 5)
                                     if isinstance(sev_norm, float) else ""),
                        **score_frame(r, box, names),
                    }
                    rows.append(row)
            writer.writerows(rows)
            written += len(rows)
            hit = sum(1 for r in rows if r["target_conf"] >= 0.25) / max(len(rows), 1)
            sig = sum(1 for r in rows if r["target_conf"] > 0) / max(len(rows), 1)
            print(f"    {condition:<14} sev={str(severity):<5} "
                  f"hit@0.25={hit:.3f}  any_signal={sig:.3f}"
                  f"{'  CLEAN' if is_clean else ''}")
    return written


# -- main ---------------------------------------------------------------------

FIELDS = [
    "sequence", "object_type", "object_category", "primary_challenge",
    "difficulty", "frame", "condition", "severity", "is_clean",
    "target_w", "target_h", "target_size_px", "sev_norm",
    "best_iou", "best_conf", "best_cls", "target_conf", "n_dets", "det_confs",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--outdir", default=str(OUT_DIR))
    ap.add_argument("--device", default="auto",
                    help="Inference device: auto (MPS>CUDA>CPU), cpu, mps, cuda, 0...")
    args = ap.parse_args()

    global DEVICE
    DEVICE = auto_device(args.device)

    out_dir = Path(args.outdir)
    out_dir.mkdir(exist_ok=True)
    catalog = load_catalog()

    seq_dirs = sorted(p for p in OTB_DIR.iterdir() if p.is_dir())
    if args.seqs:
        seq_dirs = [OTB_DIR / s for s in args.seqs]

    n_sev = sum(len(v) for v in CONDITIONS.values())
    print(f"Model: {args.model} | Stride: {args.stride} | Device: {DEVICE} | "
          f"Sequences: {len(seq_dirs)} | Severity levels: {n_sev}\n")
    model = YOLO(args.model)

    csv_path = out_dir / "per_frame.csv"
    total = 0
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for seq_dir in seq_dirs:
            if not (seq_dir / "img").exists() or \
               not (seq_dir / "groundtruth_rect.txt").exists():
                continue
            seq_name = seq_dir.name
            meta = catalog.get(seq_name, {})
            print(f"\n[{seq_name}] {meta.get('object_type','?')} | "
                  f"{meta.get('primary_challenge','?')}")
            total += run_sequence(model, seq_name, seq_dir, meta,
                                  args.stride, writer)
            f.flush()   # survive interruption

    print(f"\nDone. {total} rows -> {csv_path}")


if __name__ == "__main__":
    main()
