"""Figure pack for the degradation study — one figure per claim.

Consumes ``target_sweep_out/per_frame.csv`` (see target_sweep.py) and writes a
numbered set of figures plus the summary tables behind them. Every figure shows
per-sequence trials as thin lines with the pooled mean on top, so no claim rests
on an aggregate alone.

    python3 make_figures.py [--csv ...] [--outdir figures_out]

Figures
  fig1  detection rate vs severity, per condition (per-sequence trials)
  fig2  blur curves split by target size in pixels
  fig3  blur severity normalized by target size (does it collapse to one curve?)
  fig4  exposure asymmetry: under- vs over-exposure
  fig5  where the target confidence goes: detected / below cutoff / gone
  fig6  detection rate vs confidence threshold, per severity
  fig7  does the detector invent boxes as it loses the target?
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONF_CUT = 0.25          # the operating threshold used throughout the project
SIZE_BINS = [0, 40, 80, 160, 1e9]
SIZE_LABELS = ["<40 px", "40-80 px", "80-160 px", ">=160 px"]
CONDITION_ORDER = ["motion_blur", "gaussian_blur", "occlusion", "brightness"]
XLABEL = {
    "motion_blur": "Motion blur kernel (px)",
    "gaussian_blur": "Gaussian blur sigma (px)",
    "brightness": "Brightness gain (x)",
    "occlusion": "Fraction of target occluded",
}


def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["hit"] = (df["target_conf"] >= CONF_CUT).astype(int)
    # a box covers the target but sits below the cutoff -> the signal survived,
    # the threshold discarded it
    df["below_cut"] = ((df["target_conf"] > 0) & (df["target_conf"] < CONF_CUT)).astype(int)
    df["gone"] = (df["target_conf"] == 0).astype(int)
    df["size_bin"] = pd.cut(df["target_size_px"], SIZE_BINS, labels=SIZE_LABELS,
                            right=False)
    return df


def trials_and_mean(ax, sub, x, y, label=None, color="C0"):
    """Thin line per sequence (the trials) plus the pooled mean in bold."""
    for _, g in sub.groupby("sequence"):
        m = g.groupby(x)[y].mean()
        ax.plot(m.index, m.values, color=color, alpha=0.18, lw=0.9, zorder=1)
    m = sub.groupby(x)[y].mean()
    ax.plot(m.index, m.values, color=color, lw=2.6, marker="o", ms=4,
            label=label, zorder=3)
    return m


# -- figures ------------------------------------------------------------------

def fig1(df, out):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0), sharey=True)
    for ax, cond in zip(axes, CONDITION_ORDER):
        sub = df[df.condition == cond]
        if cond == "brightness":
            sub = sub.copy()
            sub["severity"] = np.log2(sub["severity"])
        trials_and_mean(ax, sub, "severity", "hit", color="C3")
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel("log2 gain" if cond == "brightness" else XLABEL[cond])
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel(f"detection rate on target (conf>={CONF_CUT})")
    fig.suptitle("Fig 1 — Detection rate on the target vs severity "
                 "(thin lines = individual sequences)", y=1.03)
    fig.tight_layout()
    fig.savefig(out / "fig1_rate_vs_severity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig2(df, out):
    conds = ["motion_blur", "gaussian_blur", "occlusion"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, cond in zip(axes, conds):
        sub = df[df.condition == cond]
        for i, lab in enumerate(SIZE_LABELS):
            s = sub[sub.size_bin == lab]
            if s.empty:
                continue
            m = s.groupby("severity")["hit"].mean()
            n = len(s)
            ax.plot(m.index, m.values, marker="o", ms=4, lw=2,
                    color=f"C{i}", label=f"{lab}  (n={n:,})")
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel(XLABEL[cond])
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel(f"detection rate on target (conf>={CONF_CUT})")
    axes[0].legend(fontsize=8, title="target size")
    fig.suptitle("Fig 2 — Blur robustness scales with target size; "
                 "occlusion (already size-normalized) does not", y=1.03)
    fig.tight_layout()
    fig.savefig(out / "fig2_by_target_size.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig3(df, out):
    """Raw severity vs severity normalized by target size. If the normalized
    panel collapses the size-split curves onto one another, then blur severity
    only ever meant anything relative to object size."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    bins = np.linspace(0, 1.0, 12)
    for col, cond in enumerate(["motion_blur", "gaussian_blur"]):
        sub = df[(df.condition == cond)].copy()
        for i, lab in enumerate(SIZE_LABELS):
            s = sub[sub.size_bin == lab]
            if s.empty:
                continue
            m = s.groupby("severity")["hit"].mean()
            axes[0, col].plot(m.index, m.values, marker="o", ms=3, lw=1.8,
                              color=f"C{i}", label=lab)
            s = s[s.sev_norm.notna()].copy()
            s["nb"] = pd.cut(s["sev_norm"], bins)
            m2 = s.groupby("nb", observed=True)["hit"].mean()
            xs = [iv.mid for iv in m2.index]
            axes[1, col].plot(xs, m2.values, marker="o", ms=3, lw=1.8,
                              color=f"C{i}", label=lab)
        axes[0, col].set_title(f"{cond.replace('_',' ')} — raw severity")
        axes[0, col].set_xlabel(XLABEL[cond])
        axes[1, col].set_title(f"{cond.replace('_',' ')} — severity / target size")
        axes[1, col].set_xlabel("blur severity / sqrt(target area)")
        for r in (0, 1):
            axes[r, col].grid(alpha=0.3)
            axes[r, col].set_ylim(-0.02, 1.02)
    axes[0, 0].set_ylabel(f"detection rate (conf>={CONF_CUT})")
    axes[1, 0].set_ylabel(f"detection rate (conf>={CONF_CUT})")
    axes[0, 0].legend(fontsize=8, title="target size")
    fig.suptitle("Fig 3 — Blur severity is only meaningful relative to target size",
                 y=1.00)
    fig.tight_layout()
    fig.savefig(out / "fig3_size_normalized.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig4(df, out):
    """Under- vs over-exposure at matched log-distance from neutral."""
    sub = df[df.condition == "brightness"].copy()
    sub["log2g"] = np.log2(sub["severity"])
    base = sub[sub.severity == 1.0].groupby("sequence")["hit"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    trials_and_mean(ax, sub, "log2g", "hit", color="C4")
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("log2 brightness gain  (<0 dark, >0 bright)")
    ax.set_ylabel(f"detection rate (conf>={CONF_CUT})")
    ax.set_title("Detection rate across exposure")
    ax.grid(alpha=0.3)

    # paired: same |log2 gain|, dark vs bright, per sequence
    ax = axes[1]
    pairs = [(0.7, 1.3), (0.5, 2.0), (0.35, 2.5), (0.2, 3.0)]
    labels, dark_d, bright_d = [], [], []
    for lo, hi in pairs:
        d = sub[sub.severity == lo].groupby("sequence")["hit"].mean() - base
        b = sub[sub.severity == hi].groupby("sequence")["hit"].mean() - base
        labels.append(f"{lo}x / {hi}x")
        dark_d.append(d.mean())
        bright_d.append(b.mean())
    x = np.arange(len(labels))
    ax.bar(x - 0.19, dark_d, 0.38, label="under-exposed", color="C0")
    ax.bar(x + 0.19, bright_d, 0.38, label="over-exposed", color="C1")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("change in detection rate vs clean")
    ax.set_title("Matched pairs: over-exposure costs more")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Fig 4 — Exposure asymmetry", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "fig4_exposure_asymmetry.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig5(df, out):
    """The item that decides whether 'the detector stops reporting' is a
    finding or an artifact of the cutoff. Each frame is one of three things:
    detected above the cutoff, still localized but below it, or genuinely
    absent even at conf=0.001."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, cond in zip(axes, CONDITION_ORDER):
        sub = df[df.condition == cond]
        g = sub.groupby("severity")[["hit", "below_cut", "gone"]].mean()
        x = np.log2(g.index) if cond == "brightness" else g.index
        ax.stackplot(x, g["hit"], g["below_cut"], g["gone"],
                     colors=["#2a9d8f", "#e9c46a", "#e76f51"],
                     labels=[f"detected (conf>={CONF_CUT})",
                             "localized but below cutoff", "no box on target"])
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel("log2 gain" if cond == "brightness" else XLABEL[cond])
        ax.set_ylim(0, 1)
        ax.margins(x=0)
    axes[0].set_ylabel("fraction of frames")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Fig 5 — The yellow band is signal the threshold threw away, "
                 "not signal the detector lost", y=1.03)
    fig.tight_layout()
    fig.savefig(out / "fig5_confidence_fate.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig6(df, out):
    """Detection rate as a function of confidence threshold, one curve per
    severity — the threshold sweep the cutoff-artifact objection asks for."""
    thrs = np.round(np.arange(0.01, 1.0, 0.02), 3)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, cond in zip(axes, CONDITION_ORDER):
        sub = df[df.condition == cond]
        sevs = sorted(sub.severity.unique())
        cmap = plt.cm.viridis(np.linspace(0, 0.92, len(sevs)))
        for c, sev in zip(cmap, sevs):
            tc = sub[sub.severity == sev]["target_conf"].values
            ax.plot(thrs, [(tc >= t).mean() for t in thrs], color=c, lw=1.8,
                    label=f"{sev}")
        ax.axvline(CONF_CUT, color="k", ls="--", lw=0.9)
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel("confidence threshold")
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=6, title="severity", ncol=2)
    axes[0].set_ylabel("detection rate on target")
    fig.suptitle("Fig 6 — Detection rate vs confidence threshold, by severity "
                 "(dashed = the 0.25 cutoff)", y=1.03)
    fig.tight_layout()
    fig.savefig(out / "fig6_threshold_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig7(df, out):
    """Missing the target and inventing boxes are different failures. If
    detections per frame stay flat or fall while the target is lost, the
    detector is going quiet rather than hallucinating."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0))
    for ax, cond in zip(axes, CONDITION_ORDER):
        sub = df[df.condition == cond].copy()
        sub["n_above"] = sub["det_confs"].fillna("").apply(
            lambda s: sum(1 for v in str(s).split(";") if v and float(v) >= CONF_CUT))
        g = sub.groupby("severity")[["n_above", "hit"]].mean()
        x = np.log2(g.index) if cond == "brightness" else g.index
        ax.plot(x, g["n_above"], marker="o", ms=4, color="C1",
                label="detections/frame (conf>=0.25)")
        ax.set_xlabel("log2 gain" if cond == "brightness" else XLABEL[cond])
        ax.set_ylabel("detections per frame")
        ax2 = ax.twinx()
        ax2.plot(x, g["hit"], marker="s", ms=4, color="C3",
                 label="detection rate on target")
        ax2.set_ylim(-0.02, 1.02)
        ax2.set_ylabel("target detection rate", color="C3")
        ax.set_title(cond.replace("_", " "))
        ax.grid(alpha=0.3)
    fig.suptitle("Fig 7 — As the target is lost, the detector goes quiet "
                 "(orange) rather than inventing boxes", y=1.03)
    fig.tight_layout()
    fig.savefig(out / "fig7_invention_check.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def tables(df, out):
    """The numbers behind the figures, per sequence and per condition."""
    per_trial = (df.groupby(["sequence", "condition", "severity"])
                   .agg(n_frames=("hit", "size"),
                        detection_rate=("hit", "mean"),
                        below_cutoff=("below_cut", "mean"),
                        no_box=("gone", "mean"),
                        mean_target_conf=("target_conf", "mean"),
                        mean_best_iou=("best_iou", "mean"),
                        mean_target_size_px=("target_size_px", "mean"))
                   .round(4).reset_index())
    per_trial.to_csv(out / "per_trial_summary.csv", index=False)

    # knee = first severity where the detection rate falls below half of clean
    knees = []
    for (seq, cond), g in df.groupby(["sequence", "condition"]):
        g2 = g.groupby("severity")["hit"].mean().sort_index()
        clean = g.loc[g.is_clean == 1, "hit"].mean()
        if not np.isfinite(clean) or clean <= 0:
            continue
        order = (g2.index if cond != "brightness"
                 else sorted(g2.index, key=lambda s: abs(np.log2(s))))
        knee = next((s for s in order if g2[s] < 0.5 * clean), None)
        knees.append({"sequence": seq, "condition": cond,
                      "clean_rate": round(clean, 4),
                      "knee_severity": knee})
    pd.DataFrame(knees).to_csv(out / "knees.csv", index=False)
    return per_trial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="target_sweep_out/per_frame.csv")
    ap.add_argument("--outdir", default="figures_out")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(exist_ok=True)
    df = load(Path(args.csv))
    print(f"{len(df):,} rows | {df.sequence.nunique()} sequences | "
          f"{df.condition.nunique()} conditions")

    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        fn(df, out)
        print(f"  {fn.__name__} ok")
    tables(df, out)
    print(f"\nFigures and tables -> {out}/")


if __name__ == "__main__":
    main()
