"""Figures for the fixed-tracker pass (tracker_leak.py).

Asks one question: with a tracker on top of the detector, does the privacy
filter cover more of the target's frames than the detector alone? A tracker can
bridge frames the detector misses by carrying a box through a gap on motion and
association. If that works, the leak should shrink.

    python3 make_tracker_figures.py [--csv ...] [--outdir tracker_figures_out]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDITION_ORDER = ["motion_blur", "gaussian_blur", "occlusion", "brightness"]
XLABEL = {
    "motion_blur": "Motion blur kernel (px)",
    "gaussian_blur": "Gaussian blur sigma (px)",
    "brightness": "log2 brightness gain",
    "occlusion": "Fraction of target occluded",
}
C_DET, C_TRK, C_READ, C_LEAK = "#2a9d8f", "#7b2cbf", "#3d5a80", "#e76f51"


def xvals(cond, index):
    return np.log2(index) if cond == "brightness" else np.asarray(index, float)


def load(csv_path: Path):
    df = pd.read_csv(csv_path)
    df["clip_zs_correct"] = pd.to_numeric(df["clip_zs_correct"], errors="coerce")
    df = df[df["clip_zs_correct"].notna()].copy()
    df["leak_det"] = (1 - df["det_hit"]) * df["clip_zs_correct"]
    df["leak_track"] = (1 - df["track_hit"]) * df["clip_zs_correct"]
    return df


def figT1(df, out):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), sharey=True)
    for ax, cond in zip(axes, CONDITION_ORDER):
        g = (df[df.condition == cond]
             .groupby("severity")[["det_hit", "track_hit", "clip_zs_correct"]].mean())
        x = xvals(cond, g.index)
        ax.plot(x, g["det_hit"], color=C_DET, lw=2.4, marker="o", ms=4,
                label="detector alone")
        ax.plot(x, g["track_hit"], color=C_TRK, lw=2.4, marker="D", ms=4,
                label="detector + ByteTrack")
        ax.plot(x, g["clip_zs_correct"], color=C_READ, lw=1.6, ls="--",
                label="R (CLIP zero-shot)")
        ax.fill_between(x, g["track_hit"], g["det_hit"],
                        where=(g["det_hit"] >= g["track_hit"]),
                        color=C_LEAK, alpha=0.15)
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel(XLABEL[cond])
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("target coverage rate")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Fig T1 — Adding a tracker does not recover the frames the "
                 "detector misses", y=1.04)
    fig.tight_layout()
    fig.savefig(out / "figT1_det_vs_track.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def figT2(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), width_ratios=[2, 1])

    ax = axes[0]
    clean = (df[df.is_clean == 1].groupby("sequence")[["det_hit", "track_hit"]]
             .mean().sort_values("det_hit", ascending=False))
    x = np.arange(len(clean))
    ax.bar(x - 0.2, clean["det_hit"], 0.4, color=C_DET, label="detector alone")
    ax.bar(x + 0.2, clean["track_hit"], 0.4, color=C_TRK, label="detector + tracker")
    ax.set_xticks(x)
    ax.set_xticklabels(clean.index, rotation=90, fontsize=6)
    ax.set_ylabel("target coverage on clean frames")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("Per sequence, clean video")
    ax.margins(x=0.005)

    ax = axes[1]
    g = df.groupby("condition")[["leak_det", "leak_track"]].mean().reindex(CONDITION_ORDER)
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["leak_det"], 0.4, color=C_DET, label="detector alone")
    ax.bar(x + 0.2, g["leak_track"], 0.4, color=C_TRK, label="detector + tracker")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in g.index], fontsize=8)
    ax.set_ylabel("leak rate (CLIP oracle)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("Leak rate, pooled over severity")

    fig.suptitle("Fig T2 — The tracker follows a track, not the target", y=1.01)
    fig.tight_layout()
    fig.savefig(out / "figT2_per_sequence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tracker_out/per_frame_tracked.csv")
    ap.add_argument("--outdir", default="tracker_figures_out")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(exist_ok=True)
    df = load(Path(args.csv))
    print(f"{len(df):,} tracked frames | {df.sequence.nunique()} sequences")

    figT1(df, out)
    print("  figT1 ok")
    figT2(df, out)
    print("  figT2 ok")

    (df.groupby(["condition", "severity"])
       .agg(n=("det_hit", "size"),
            det_hit=("det_hit", "mean"),
            track_hit=("track_hit", "mean"),
            R_clip=("clip_zs_correct", "mean"),
            leak_det=("leak_det", "mean"),
            leak_track=("leak_track", "mean"),
            switches=("switches_so_far", "max"))
       .round(4).reset_index()
       .to_csv(out / "tracker_summary.csv", index=False))
    print(f"\nFigures and tables -> {out}/")


if __name__ == "__main__":
    main()
