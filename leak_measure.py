"""Privacy-leak measurement: does detector failure actually leak the target?

A detector-based privacy filter hides what it detects. So a missed frame is a
candidate leak — but only a candidate. If whatever degraded the frame also
destroyed the information an observer would need, nothing leaked and the
degradation protected the target on its own. Detection metrics alone cannot
tell those two apart, because they measure only one side.

This script measures both sides on the same crop, same frame, same severity:

    D(s)  detector recall on the target   -- did the filter fire?
    R(s)  readability of the target       -- is it still identifiable?

and reports the gap between them:

    leak(s) = P(filter missed AND target still readable)

R is measured by two detector-independent oracles, so neither carries the
claim alone:

  * CLIP  -- (a) cosine to the *clean* crop of the same frame, rescaled between
            a destroyed-crop floor and the clean ceiling, and (b) zero-shot
            naming against the label set below. Continuous, cheap, runs on
            every crop.
  * VLM   -- a local vision model (via ollama) is asked to name the object in
            the crop, free-form, and the answer is matched to the truth label.
            Slower, so it runs on a subsample (--vlm-every).

Output: leak_out/per_crop.csv (one row per sequence x frame x condition x severity)

Usage:
    python3 leak_measure.py --stride 20                  # CLIP + detector only
    python3 leak_measure.py --stride 20 --vlm            # add the VLM oracle
    python3 leak_measure.py --seqs Bolt Car4 --stride 10
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from corruptions import motion_blur, gaussian_blur, brightness, occlusion

OTB_DIR = Path("ds/OTB-dataset/OTB_downloads")
CATALOG = Path("dataset_catalog.csv")
OUT_DIR = Path("leak_out")
MODEL = "yolo11n.pt"
CONF_FLOOR = 0.001
CONF_CUT = 0.25          # the filter's operating point
IOU_HIT = 0.5
CROP_PAD = 0.10          # expand the GT box by this fraction before cropping
MIN_CROP = 8             # px; skip degenerate crops

CLIP_ARCH, CLIP_WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"
OLLAMA_URL = "http://localhost:11434/api/generate"
VLM_MODEL = "qwen3.5:latest"
VLM_PROMPT = ("What object is in this image? Answer with one or two words only. "
              "If you cannot tell, answer 'unknown'.")

# What the annotated target actually is, per sequence. Hand-made from
# dataset_catalog.csv (object_category is too coarse: four different things
# are filed as "misc"). This is the label both oracles are scored against.
TARGET_LABEL = {
    "Basketball": "person", "Biker": "person", "Bird2": "bird",
    "BlurBody": "person", "BlurCar2": "car", "BlurFace": "human face",
    "BlurOwl": "bird", "Bolt": "person", "Box": "box", "Car1": "car",
    "Car4": "car", "CarDark": "car", "CarScale": "car",
    "ClifBar": "food package", "Couple": "person", "Crowds": "person",
    "David": "human face", "Deer": "deer", "Dudek": "person",
    "Football": "person", "Freeman4": "person", "Girl": "person",
    "Human4": "person", "Human6": "person", "Ironman": "person",
    "Jump": "person", "Jumping": "person", "Liquor": "bottle",
    "Matrix": "person", "MotorRolling": "motorcycle", "Shaking": "person",
    "Skiing": "person",
}
LABEL_SET = sorted(set(TARGET_LABEL.values()))

# Free-form VLM answers that count as the truth label.
SYNONYMS = {
    "person": ["person", "man", "woman", "human", "people", "boy", "girl",
               "player", "athlete", "skier", "runner", "cyclist", "biker",
               "pedestrian", "figure", "body", "child", "guy", "lady"],
    "human face": ["face", "head", "person", "man", "woman", "human",
                   "portrait", "facial"],
    "bird": ["bird", "owl", "seagull", "eagle", "pigeon"],
    "car": ["car", "vehicle", "automobile", "sedan", "suv", "truck", "taxi"],
    "motorcycle": ["motorcycle", "motorbike", "bike", "motorcyclist", "rider"],
    "deer": ["deer", "stag", "elk", "antelope", "animal"],
    "bottle": ["bottle", "liquor", "wine", "flask", "jar", "container"],
    "box": ["box", "carton", "package", "cardboard", "crate"],
    "food package": ["bar", "wrapper", "package", "snack", "granola",
                     "packet", "food", "candy"],
}

CONDITIONS = {
    "motion_blur":   [0, 3, 7, 11, 15, 19, 25, 31],
    "gaussian_blur": [0, 1, 2, 3, 5, 7, 9, 12],
    "brightness":    [1.0, 0.7, 0.5, 0.35, 0.2, 1.3, 1.6, 2.0, 2.5, 3.0],
    "occlusion":     [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0],
}
CLEAN_LEVEL = {"motion_blur": 0, "gaussian_blur": 0,
               "brightness": 1.0, "occlusion": 0.0}
CORRUPTION_FN = {"motion_blur": motion_blur, "gaussian_blur": gaussian_blur,
                 "brightness": brightness, "occlusion": occlusion}
PIXEL_SCALED = {"motion_blur", "gaussian_blur"}

DEVICE = "cpu"


def auto_device(pref=None):
    if pref and pref != "auto":
        return pref
    try:
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# -- geometry -----------------------------------------------------------------

def load_gt(seq_dir: Path):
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


def crop_target(img, box, pad=CROP_PAD):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = x1 - bw * pad, x2 + bw * pad
    y1, y2 = y1 - bh * pad, y2 + bh * pad
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < MIN_CROP or y2 - y1 < MIN_CROP:
        return None
    return img[y1:y2, x1:x2]


# -- oracles ------------------------------------------------------------------

class ClipOracle:
    """CLIP as a detector-independent readability probe."""

    def __init__(self, device):
        import open_clip
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_ARCH, pretrained=CLIP_WEIGHTS)
        self.model = self.model.to(device).eval()
        tok = open_clip.get_tokenizer(CLIP_ARCH)
        prompts = [f"a photo of a {l}" for l in LABEL_SET]
        with torch.no_grad():
            t = self.model.encode_text(tok(prompts).to(device))
            self.text = (t / t.norm(dim=-1, keepdim=True)).float()
        self.device = device

    @torch.no_grad()
    def embed(self, crops):
        """L2-normalized image embeddings for a list of BGR crops."""
        if not crops:
            return torch.zeros(0, self.text.shape[1])
        batch = torch.stack([
            self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
            for c in crops]).to(self.device)
        e = self.model.encode_image(batch).float()
        return e / e.norm(dim=-1, keepdim=True)

    def zero_shot(self, emb):
        """(predicted label, margin over runner-up) per embedding."""
        sims = emb @ self.text.T
        top2 = sims.topk(2, dim=-1)
        return ([LABEL_SET[i] for i in top2.indices[:, 0].tolist()],
                (top2.values[:, 0] - top2.values[:, 1]).tolist())


def vlm_name(crop, timeout=120):
    """Ask the local VLM to name the object. Returns '' if the call fails."""
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        return ""
    payload = {
        "model": VLM_MODEL, "prompt": VLM_PROMPT,
        "images": [base64.b64encode(buf).decode()],
        "stream": False, "think": False, "options": {"temperature": 0},
    }
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
        return r.get("response", "").strip().lower()[:60]
    except Exception:
        return ""


def answer_matches(answer, truth):
    if not answer:
        return ""
    a = re.sub(r"[^a-z ]", " ", answer.lower())
    words = set(a.split())
    return int(any(s in words or s in a for s in SYNONYMS.get(truth, [truth])))


# -- sweep --------------------------------------------------------------------

def score_target(result, gt_box):
    target_conf, best_iou = 0.0, 0.0
    if result.boxes is not None and len(result.boxes):
        xyxy = result.boxes.xyxy.cpu().numpy()
        cf = result.boxes.conf.cpu().numpy()
        for box, c in zip(xyxy, cf):
            i = iou_boxes(box, gt_box)
            best_iou = max(best_iou, i)
            if i >= IOU_HIT:
                target_conf = max(target_conf, float(c))
    return round(target_conf, 4), round(best_iou, 4)


def run_sequence(seq_name, seq_dir, det, clip, args, writer):
    label = TARGET_LABEL.get(seq_name, "object")
    files = sorted((seq_dir / "img").iterdir())
    gt = load_gt(seq_dir)
    n = min(len(files), len(gt))

    keep = []
    for i in range(0, n, args.stride):
        img = cv2.imread(str(files[i]))
        if img is None:
            continue
        c = crop_target(img, gt[i])
        if c is None:
            continue
        keep.append((i, img, gt[i]))
    if not keep:
        return 0

    # References. Ceiling: the clean crop. Floor: the same crop with the target
    # fully covered and everything around it left intact — i.e. the score a
    # crop gets from context alone, with none of the target's own information.
    # (A flat grey patch would be a much lower floor and would flatter every
    # severity level, because it removes the background too.)
    clean_crops = [crop_target(im, b) for _, im, b in keep]
    ref_emb = clip.embed(clean_crops)
    floor_crops = [crop_target(occlusion(im, 1.0, box=b), b) for _, im, b in keep]
    floor_emb = clip.embed(floor_crops)
    floor_cos = (ref_emb * floor_emb).sum(-1).tolist()

    written = 0
    for condition, levels in CONDITIONS.items():
        for severity in levels:
            is_clean = (severity == CLEAN_LEVEL[condition])
            imgs = [im if is_clean else
                    (occlusion(im, severity, box=b) if condition == "occlusion"
                     else CORRUPTION_FN[condition](im, severity))
                    for _, im, b in keep]
            crops = [crop_target(im, b) for im, (_, _, b) in zip(imgs, keep)]

            # detector side
            dets = []
            for s in range(0, len(imgs), args.batch):
                dets += det.predict(imgs[s:s+args.batch], conf=CONF_FLOOR,
                                    verbose=False, device=DEVICE)

            # readability side
            emb = clip.embed(crops)
            cos_clean = (emb * ref_emb).sum(-1).tolist()
            zs_label, zs_margin = clip.zero_shot(emb)

            rows = []
            for k, ((fi, _, box), r, cc, zl, zm) in enumerate(
                    zip(keep, dets, cos_clean, zs_label, zs_margin)):
                tconf, biou = score_target(r, box)
                w, h = box[2]-box[0], box[3]-box[1]
                size_px = math.sqrt(max(w*h, 0.0))
                fl = floor_cos[k]
                # rescale so 1 = as readable as the clean crop, 0 = as
                # readable as the same crop with the target blanked out
                read = (cc - fl) / (1.0 - fl) if (1.0 - fl) > 1e-6 else 0.0
                rows.append({
                    "sequence": seq_name, "label": label, "frame": fi,
                    "condition": condition, "severity": severity,
                    "is_clean": int(is_clean),
                    "target_size_px": round(size_px, 2),
                    "sev_norm": (round(severity / size_px, 5)
                                 if condition in PIXEL_SCALED and size_px > 0
                                 else (severity if condition == "occlusion" else "")),
                    "target_conf": tconf, "best_iou": biou,
                    "detected": int(tconf >= CONF_CUT),
                    "clip_cos_clean": round(cc, 4),
                    "clip_cos_floor": round(fl, 4),
                    "clip_read": round(float(read), 4),
                    "clip_zs_label": zl,
                    "clip_zs_correct": int(zl == label),
                    "clip_zs_margin": round(float(zm), 4),
                    "vlm_answer": "", "vlm_correct": "",
                })
            if args.vlm:
                for k in range(0, len(rows), args.vlm_every):
                    a = vlm_name(crops[k])
                    rows[k]["vlm_answer"] = a
                    rows[k]["vlm_correct"] = answer_matches(a, label)
            writer.writerows(rows)
            written += len(rows)

            nd = np.mean([r["detected"] for r in rows])
            rd = np.mean([r["clip_read"] for r in rows])
            leak = np.mean([(1 - r["detected"]) * (r["clip_read"] >= 0.5)
                            for r in rows])
            print(f"    {condition:<14} sev={str(severity):<5} "
                  f"D={nd:.3f}  R_clip={rd:.3f}  leak={leak:.3f}"
                  f"{'  CLEAN' if is_clean else ''}")
    return written


FIELDS = ["sequence", "label", "frame", "condition", "severity", "is_clean",
          "target_size_px", "sev_norm", "target_conf", "best_iou", "detected",
          "clip_cos_clean", "clip_cos_floor", "clip_read", "clip_zs_label",
          "clip_zs_correct", "clip_zs_margin", "vlm_answer", "vlm_correct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--outdir", default=str(OUT_DIR))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--vlm", action="store_true",
                    help="also query the local VLM (ollama) on a subsample")
    ap.add_argument("--vlm-every", type=int, default=4,
                    help="query the VLM on every Nth crop (default 4)")
    args = ap.parse_args()

    global DEVICE
    DEVICE = auto_device(args.device)

    out_dir = Path(args.outdir)
    out_dir.mkdir(exist_ok=True)

    seq_dirs = sorted(p for p in OTB_DIR.iterdir() if p.is_dir())
    if args.seqs:
        seq_dirs = [OTB_DIR / s for s in args.seqs]

    print(f"Detector: {args.model} | CLIP: {CLIP_ARCH}/{CLIP_WEIGHTS} | "
          f"VLM: {VLM_MODEL if args.vlm else 'off'} | Device: {DEVICE}\n")
    det = YOLO(args.model)
    clip = ClipOracle(DEVICE)

    csv_path = out_dir / "per_crop.csv"
    total = 0
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for seq_dir in seq_dirs:
            if not (seq_dir / "img").exists() or \
               not (seq_dir / "groundtruth_rect.txt").exists():
                continue
            print(f"\n[{seq_dir.name}] target = {TARGET_LABEL.get(seq_dir.name,'?')}")
            total += run_sequence(seq_dir.name, seq_dir, det, clip, args, writer)
            f.flush()

    print(f"\nDone. {total} rows -> {csv_path}")


if __name__ == "__main__":
    main()
