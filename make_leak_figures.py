"""Figure pack for the privacy-leak measurement.

Consumes ``leak_out/per_crop.csv`` (see leak_measure.py), which carries both
sides of the question on every crop: whether the detector-based filter fired,
and whether the target was still identifiable to something that is not the
detector.

    D(s)     detection rate on the target      -- did the filter fire?
    R(s)     readability of the target         -- is it still identifiable?
    leak(s)  P(filter missed AND still readable)

A missed frame is not a leak by itself. If the degradation that defeated the
detector also destroyed the target, nothing leaked and the degradation did the
hiding. These figures separate those two outcomes.

Readability oracles, in order of how much weight they carry here:

  vlm        a local VLM names the crop free-form and the answer is matched to
             the truth label. Primary: no fixed label set, so no chance-level
             inflation, and "unknown" is a real answer. Runs on a subsample.
  clip_zs    CLIP zero-shot over the sequence label set. Full coverage, but the
             label set is 55% "person", so a degenerate guesser already scores
             high -- the majority-label rate is drawn as a reference line.
  clip_read  cosine to the clean crop, rescaled between the clean crop and the
             same crop with the target blanked out. Only meaningful for
             occlusion: the floor keeps the background sharp, so for blur and
             exposure (which degrade the background too) a corrupted crop can
             score below its own floor. Restricted to occlusion accordingly.

    python3 make_leak_figures.py [--csv ...] [--outdir leak_figures_out]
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
C_DET, C_READ, C_LEAK = "#2a9d8f", "#3d5a80", "#e76f51"


def xvals(cond, index):
    return np.log2(index) if cond == "brightness" else np.asarray(index, float)


def load(csv_path: Path):
    df = pd.read_csv(csv_path)
    df["missed"] = 1 - df["detected"]
    # VLM subsample: rows where the call actually returned an answer
    vlm = df[df["vlm_correct"].notna()].copy()
    vlm["vlm_correct"] = vlm["vlm_correct"].astype(int)
    vlm["leak"] = vlm["missed"] * vlm["vlm_correct"]
    vlm["safe_miss"] = vlm["missed"] * (1 - vlm["vlm_correct"])
    df["leak_clip"] = df["missed"] * df["clip_zs_correct"]
    return df, vlm


def majority_rate(df):
    """What a guesser that always answers the most common label would score."""
    per_seq = df.groupby("sequence")["label"].first()
    counts = per_seq.value_counts()
    return counts.iloc[0] / counts.sum()


# -- figures ------------------------------------------------------------------

def figL1(df, vlm, out):
    """The core figure: the two curves and the gap between them."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), sharey=True)
    for ax, cond in zip(axes, CONDITION_ORDER):
        d = df[df.condition == cond].groupby("severity")["detected"].mean()
        v = vlm[vlm.condition == cond].groupby("severity")["vlm_correct"].mean()
        z = df[df.condition == cond].groupby("severity")["clip_zs_correct"].mean()
        x = xvals(cond, d.index)
        xv = xvals(cond, v.index)

        ax.fill_between(xv, d.reindex(v.index).values, v.values,
                        where=(v.values >= d.reindex(v.index).values),
                        color=C_LEAK, alpha=0.22, label="leak zone")
        ax.plot(x, d.values, color=C_DET, lw=2.6, marker="o", ms=4,
                label="D: filter fired")
        ax.plot(xv, v.values, color=C_READ, lw=2.6, marker="s", ms=4,
                label="R: VLM still names it")
        ax.plot(x, z.values, color=C_READ, lw=1.4, ls="--", alpha=0.75,
                label="R: CLIP zero-shot")
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel(XLABEL[cond])
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("rate")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Fig L1 — The filter fails faster than the target becomes "
                 "unreadable; the shaded gap is where privacy actually leaks",
                 y=1.04)
    fig.tight_layout()
    fig.savefig(out / "figL1_D_vs_R.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def figL2(vlm, out):
    """Every frame is one of three outcomes. Only one of them is a leak."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, cond in zip(axes, CONDITION_ORDER):
        g = (vlm[vlm.condition == cond]
             .groupby("severity")[["detected", "leak", "safe_miss"]].mean())
        x = xvals(cond, g.index)
        ax.stackplot(x, g["detected"], g["leak"], g["safe_miss"],
                     colors=[C_DET, C_LEAK, "#8d99ae"],
                     labels=["filter fired (hidden)",
                             "LEAK: missed but still readable",
                             "missed, but unreadable anyway"])
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel(XLABEL[cond])
        ax.set_ylim(0, 1)
        ax.margins(x=0)
    axes[0].set_ylabel("fraction of frames")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Fig L2 — Outcome of every frame: hidden, leaked, or "
                 "destroyed by the degradation itself", y=1.04)
    fig.tight_layout()
    fig.savefig(out / "figL2_outcome_composition.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def figL3(vlm, out):
    """The filter needs every frame; whoever is looking needs one. The mean
    leak rate understates the exposure, so plot it against P(at least one
    leaked frame somewhere in the sequence). Each condition gets its own panel
    because their severity scales are not comparable."""
    fig = plt.figure(figsize=(17, 8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.42)

    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    for ax, cond in zip(axes, CONDITION_ORDER):
        sub = vlm[vlm.condition == cond]
        any_leak = (sub.groupby(["severity", "sequence"])["leak"].max()
                       .groupby("severity").mean())
        mean_leak = sub.groupby("severity")["leak"].mean()
        x = xvals(cond, any_leak.index)
        ax.plot(x, any_leak.values, color=C_LEAK, lw=2.4, marker="o", ms=4,
                label="P(>=1 leaked frame in the sequence)")
        ax.plot(x, mean_leak.values, color=C_LEAK, lw=1.4, ls=":", marker=".",
                label="mean leak rate per frame")
        ax.fill_between(x, mean_leak.values, any_leak.values,
                        color=C_LEAK, alpha=0.15)
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel(XLABEL[cond])
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("rate")
    axes[0].legend(fontsize=7, loc="upper left")

    ax = fig.add_subplot(gs[1, :])
    per_seq = vlm.groupby("sequence")["leak"].mean().sort_values(ascending=False)
    labels = vlm.groupby("sequence")["label"].first()
    ax.bar(range(len(per_seq)), per_seq.values, color=C_LEAK)
    ax.set_xticks(range(len(per_seq)))
    ax.set_xticklabels([f"{i}\n({labels[i]})" for i in per_seq.index],
                       rotation=90, fontsize=6)
    ax.set_ylabel("mean leak rate")
    ax.grid(alpha=0.3, axis="y")
    ax.set_title("Leak rate per sequence (all conditions and severities pooled)")
    ax.margins(x=0.005)

    fig.suptitle("Fig L3 — One readable frame is enough: per-sequence exposure "
                 "far exceeds the per-frame mean", y=0.97)
    fig.savefig(out / "figL3_attacker_one_frame.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def figL4(df, vlm, out):
    """Vocabulary vs visibility, on clean frames. Where the VLM names a target
    the detector never reports, the failure was the class list, not the image."""
    cv = vlm[vlm.is_clean == 1].groupby("sequence").agg(
        vlm_correct=("vlm_correct", "mean"), detected=("detected", "mean"))
    cv["label"] = df.groupby("sequence")["label"].first()
    cv = cv.sort_values("detected")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    y = np.arange(len(cv))
    ax.barh(y - 0.2, cv["detected"], 0.4, color=C_DET, label="detector reports it")
    ax.barh(y + 0.2, cv["vlm_correct"], 0.4, color=C_READ, label="VLM names it")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{i}  ({l})" for i, l in zip(cv.index, cv["label"])],
                       fontsize=6)
    ax.set_xlabel("rate on clean frames")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    ax.set_title("Clean frames: what each one can see")

    ax = axes[1]
    gap = (vlm[(vlm.is_clean == 1)]
           .assign(silent_but_named=lambda t: t.missed * t.vlm_correct)
           .groupby("sequence")["silent_but_named"].mean().sort_values())
    ax.barh(gap.index, gap.values, color="#f4a261")
    ax.set_xlabel("fraction of CLEAN frames where the detector is silent\n"
                  "but the VLM names the target correctly")
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(alpha=0.3, axis="x")
    ax.set_title("Vocabulary gap, before any degradation")
    fig.suptitle("Fig L4 — The filter already fails on undegraded video", y=1.03)
    fig.tight_layout()
    fig.savefig(out / "figL4_vocabulary_gap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def figL5(df, vlm, out):
    """Do the two readability oracles agree, and does the continuous CLIP score
    predict what the VLM says? If not, R rests on one model's opinion."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    ax = axes[0]
    tab = pd.crosstab(vlm["vlm_correct"], vlm["clip_zs_correct"],
                      normalize=True)
    im = ax.imshow(tab.values, cmap="Blues", vmin=0)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            ax.text(j, i, f"{tab.values[i, j]:.2f}", ha="center", va="center",
                    color="k", fontsize=11)
    ax.set_xticks(range(tab.shape[1]))
    ax.set_xticklabels(["CLIP wrong", "CLIP right"][:tab.shape[1]])
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels(["VLM wrong", "VLM right"][:tab.shape[0]])
    agree = (vlm["vlm_correct"] == vlm["clip_zs_correct"]).mean()
    ax.set_title(f"Oracle agreement ({agree:.0%})")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1]
    v = vlm[vlm.condition == "occlusion"].copy()
    v["bin"] = pd.cut(v["clip_read"], np.linspace(0, 1, 11))
    m = v.groupby("bin", observed=True)["vlm_correct"].agg(["mean", "size"])
    ax.plot([iv.mid for iv in m.index], m["mean"], marker="o", color=C_READ)
    ax.set_xlabel("CLIP readability score (occlusion only)")
    ax.set_ylabel("P(VLM names the target correctly)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.set_title("Does the continuous score mean anything?")

    ax = axes[2]
    sub = df[df.condition == "occlusion"]
    d = sub.groupby("severity")["detected"].mean()
    r = sub.groupby("severity")["clip_read"].mean()
    ax.plot(d.index, d.values, color=C_DET, lw=2.4, marker="o", ms=4,
            label="D: filter fired")
    ax.plot(r.index, r.values, color=C_READ, lw=2.4, marker="s", ms=4,
            label="R: CLIP readability")
    ax.fill_between(r.index, d.values, r.values, where=(r.values >= d.values),
                    color=C_LEAK, alpha=0.2)
    ax.set_xlabel("Fraction of target occluded")
    ax.set_ylabel("rate / score")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Continuous readability, occlusion")
    fig.suptitle("Fig L5 — Validating the readability oracles against each other",
                 y=1.03)
    fig.tight_layout()
    fig.savefig(out / "figL5_oracle_validation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def figL6(df, vlm, out):
    """CLIP zero-shot over the full grid, with the majority-label rate drawn in
    so a degenerate guesser is not mistaken for readability."""
    chance = majority_rate(df)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0), sharey=True)
    for ax, cond in zip(axes, CONDITION_ORDER):
        sub = df[df.condition == cond]
        d = sub.groupby("severity")["detected"].mean()
        z = sub.groupby("severity")["clip_zs_correct"].mean()
        lk = sub.groupby("severity")["leak_clip"].mean()
        x = xvals(cond, d.index)
        ax.plot(x, d.values, color=C_DET, lw=2.2, marker="o", ms=4, label="D")
        ax.plot(x, z.values, color=C_READ, lw=2.2, marker="s", ms=4,
                label="R (CLIP zero-shot)")
        ax.plot(x, lk.values, color=C_LEAK, lw=2.2, marker="^", ms=4,
                label="leak")
        ax.axhline(chance, color="k", ls=":", lw=1,
                   label=f"always-guess-majority ({chance:.2f})")
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel(XLABEL[cond])
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("rate")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Fig L6 — Full-coverage view (every crop), CLIP oracle", y=1.03)
    fig.tight_layout()
    fig.savefig(out / "figL6_clip_full_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def tables(df, vlm, out):
    a = (df.groupby(["condition", "severity"])
           .agg(n=("detected", "size"),
                D_detected=("detected", "mean"),
                R_clip_zs=("clip_zs_correct", "mean"),
                clip_read=("clip_read", "mean"),
                leak_clip=("leak_clip", "mean")))
    b = (vlm.groupby(["condition", "severity"])
           .agg(n_vlm=("vlm_correct", "size"),
                R_vlm=("vlm_correct", "mean"),
                leak_vlm=("leak", "mean"),
                safe_miss=("safe_miss", "mean")))
    a.join(b).round(4).reset_index().to_csv(out / "leak_summary.csv", index=False)

    (vlm.groupby(["sequence", "condition", "severity"])
        .agg(n=("vlm_correct", "size"),
             D_detected=("detected", "mean"),
             R_vlm=("vlm_correct", "mean"),
             leak=("leak", "mean"))
        .round(4).reset_index()
        .to_csv(out / "leak_per_trial.csv", index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="leak_out/per_crop.csv")
    ap.add_argument("--outdir", default="leak_figures_out")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(exist_ok=True)
    df, vlm = load(Path(args.csv))
    print(f"{len(df):,} crops | {df.sequence.nunique()} sequences | "
          f"{len(vlm):,} with a VLM judgement")

    for fn in (figL1, figL2, figL3, figL4, figL5, figL6):
        n = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        fn(*[{"df": df, "vlm": vlm, "out": out}[k] for k in n])
        print(f"  {fn.__name__} ok")
    tables(df, vlm, out)
    print(f"\nFigures and tables -> {out}/")


if __name__ == "__main__":
    main()
