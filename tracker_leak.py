"""Does holding a tracker fixed change the privacy picture?

The rest of the study measures a per-frame detector. But a privacy filter is
normally run with a tracker on top, and a tracker can bridge frames the
detector misses: it keeps a box on the target through a gap using motion and
association rather than fresh evidence. If that works, tracking should close
part of the leak gap. If it does not, the filter's exposure is a detector
problem and no amount of association will fix it.

One detector (yolo11n) and one tracker (ByteTrack), both held fixed, evaluated
under the same four conditions as everything else. This is not a tracker
comparison — the tracker is a constant here, not a variable.

The follower is seeded with the ground-truth box on the first frame it can
lock, and after that it is on its own: re-acquisition falls back to its own
last known box, never to the ground truth. Telling it what to hide once is
realistic; feeding it the answer every frame is not.

Frames are consecutive (stride 1) because association needs temporal
continuity, so each sequence is capped at --max-frames rather than sampled
across its whole length.

Output: tracker_out/per_frame_tracked.csv

Usage:
    python3 tracker_leak.py
    python3 tracker_leak.py --seqs Bolt Dudek --max-frames 120
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from corruptions import motion_blur, gaussian_blur, brightness, occlusion
from leak_measure import ClipOracle, TARGET_LABEL, crop_target, auto_device
from otb_io import OTB_DIR, has_sequence, iou_boxes, load_gt
from single_target import TargetFollower

OUT_DIR = Path("tracker_out")
MODEL = "yolo11n.pt"
TRACKER = "bytetrack.yaml"
CONF = 0.25              # the filter's operating point, same as everywhere else
IOU_HIT = 0.5
MAX_FRAMES = 200

# Reduced ladders: tracking cannot be batched, so this pass buys temporal
# continuity by spending fewer severity steps. Endpoints match the full sweep.
CONDITIONS = {
    "motion_blur":   [0, 7, 15, 25, 31],
    "gaussian_blur": [0, 2, 5, 9, 12],
    "brightness":    [1.0, 0.5, 0.2, 2.0, 3.0],
    "occlusion":     [0.0, 0.3, 0.45, 0.6, 0.9],
}
CLEAN_LEVEL = {"motion_blur": 0, "gaussian_blur": 0,
               "brightness": 1.0, "occlusion": 0.0}
CORRUPTION_FN = {"motion_blur": motion_blur, "gaussian_blur": gaussian_blur,
                 "brightness": brightness, "occlusion": occlusion}
PIXEL_SCALED = {"motion_blur", "gaussian_blur"}

DEVICE = "cpu"


def run_condition(det, clip, keep, seq_name, label, condition, severity, args):
    """One sequential tracking pass over a corrupted sequence."""
    is_clean = (severity == CLEAN_LEVEL[condition])
    follower = TargetFollower()
    rows, crops = [], []

    for n, (fi, frame, box) in enumerate(keep):
        img = (frame if is_clean else
               (occlusion(frame, severity, box=box) if condition == "occlusion"
                else CORRUPTION_FN[condition](frame, severity)))

        r = det.track(img, persist=(n > 0), conf=CONF, tracker=args.tracker,
                      device=DEVICE, verbose=False)[0]

        det_boxes = np.zeros((0, 4))
        det_hit = 0
        if r.boxes is not None and len(r.boxes):
            det_boxes = r.boxes.xyxy.cpu().numpy()
            det_hit = int(any(iou_boxes(b, box) >= IOU_HIT for b in det_boxes))

        # ByteTrack leaves `id` unset until a track is confirmed. Those boxes
        # are detections, not tracks — substituting positional indices for the
        # missing IDs would collide with real track IDs on later frames and
        # make the follower re-acquire every time the tracker confirms one.
        xyxy, ids, classes = np.zeros((0, 4)), [], None
        if r.boxes is not None and len(r.boxes) and r.boxes.id is not None:
            xyxy = det_boxes
            classes = r.boxes.cls.cpu().numpy().astype(int)
            ids = r.boxes.id.cpu().numpy().astype(int).tolist()

        # Initialization: on the first frame where a detection genuinely
        # covers the target (IoU >= IOU_HIT), that track is named as the one
        # to follow. A looser seed locks onto whatever happens to be nearby —
        # on a sequence with several similar objects that measures a bad
        # initialization rather than the tracker. After the lock the follower
        # is on its own: re-acquisition uses its own last box, never the
        # ground truth.
        if follower.target_id is None and follower.want_id is None and len(xyxy):
            best_i, best_v = -1, IOU_HIT
            for i, b in enumerate(xyxy):
                v = iou_boxes(b, box)
                if v >= best_v:
                    best_i, best_v = i, v
            if best_i >= 0:
                follower.want_id = ids[best_i]

        if follower.target_id is not None or follower.want_id is not None:
            tbox, tid, status = follower.update(ids, xyxy, classes, ref_box=None)
        else:
            tbox, tid, status = None, None, "waiting"
        track_hit = int(tbox is not None and iou_boxes(tbox, box) >= IOU_HIT)

        w, h = box[2]-box[0], box[3]-box[1]
        size_px = math.sqrt(max(w*h, 0.0))
        crops.append(crop_target(img, box))
        rows.append({
            "sequence": seq_name, "label": label, "frame": fi,
            "condition": condition, "severity": severity,
            "is_clean": int(is_clean),
            "target_size_px": round(size_px, 2),
            "sev_norm": (round(severity / size_px, 5)
                         if condition in PIXEL_SCALED and size_px > 0
                         else (severity if condition == "occlusion" else "")),
            "det_hit": det_hit, "track_hit": track_hit,
            "track_status": status,
            "track_id": tid if tid is not None else "",
            "switches_so_far": follower.n_switches,
        })

    # readability on the same crops, so D and R are paired frame by frame
    valid = [(i, c) for i, c in enumerate(crops) if c is not None]
    for row in rows:
        row["clip_zs_correct"], row["clip_read_cos"] = "", ""
    if valid:
        emb = clip.embed([c for _, c in valid])
        zs_label, _ = clip.zero_shot(emb)
        for (i, _), zl in zip(valid, zs_label):
            rows[i]["clip_zs_correct"] = int(zl == label)

    return rows, follower


FIELDS = ["sequence", "label", "frame", "condition", "severity", "is_clean",
          "target_size_px", "sev_norm", "det_hit", "track_hit", "track_status",
          "track_id", "switches_so_far", "clip_zs_correct", "clip_read_cos"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tracker", default=TRACKER)
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    ap.add_argument("--outdir", default=str(OUT_DIR))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    global DEVICE
    DEVICE = auto_device(args.device)

    out_dir = Path(args.outdir)
    out_dir.mkdir(exist_ok=True)
    seq_dirs = sorted(p for p in OTB_DIR.iterdir() if p.is_dir())
    if args.seqs:
        seq_dirs = [OTB_DIR / s for s in args.seqs]

    print(f"Detector: {args.model} | Tracker: {args.tracker} | conf={CONF} | "
          f"Device: {DEVICE} | <= {args.max_frames} consecutive frames/seq\n")
    det = YOLO(args.model)
    clip = ClipOracle(DEVICE)

    csv_path = out_dir / "per_frame_tracked.csv"
    total = 0
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for seq_dir in seq_dirs:
            if not has_sequence(seq_dir):
                continue
            seq_name = seq_dir.name
            label = TARGET_LABEL.get(seq_name, "object")
            files = sorted((seq_dir / "img").iterdir())
            gt = load_gt(seq_dir)
            n = min(len(files), len(gt), args.max_frames)
            keep = []
            for i in range(n):
                img = cv2.imread(str(files[i]))
                if img is not None and crop_target(img, gt[i]) is not None:
                    keep.append((i, img, gt[i]))
            if not keep:
                continue
            print(f"\n[{seq_name}] target = {label} | {len(keep)} frames")

            for condition, levels in CONDITIONS.items():
                for severity in levels:
                    rows, follower = run_condition(
                        det, clip, keep, seq_name, label, condition, severity, args)
                    writer.writerows(rows)
                    total += len(rows)
                    d = np.mean([r["det_hit"] for r in rows])
                    t = np.mean([r["track_hit"] for r in rows])
                    print(f"    {condition:<14} sev={str(severity):<5} "
                          f"det={d:.3f} track={t:.3f} switches={follower.n_switches}"
                          f"{'  CLEAN' if severity == CLEAN_LEVEL[condition] else ''}")
                f.flush()

    print(f"\nDone. {total} rows -> {csv_path}")


if __name__ == "__main__":
    main()
