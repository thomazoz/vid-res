# Degradation, Recognition, and Visual Privacy

**Final report — Thomas Rizk**
Supervisor: Salam Tabet

---

## Research question

> **When degradation causes a detector-based privacy filter to miss an object, is that object still identifiable in the frame — that is, does filter failure actually produce a privacy leak?**

The progress report measured only whether the detector found the target. That is one side of the question. A missed frame is a leak *only if* the target is still readable in it; if the degradation that defeated the detector also destroyed the target, nothing leaked and the degradation did the hiding by itself. This report adds the second side and measures the gap between them.

---

## What changed since the progress report

| Comment | What was done |
|---|---|
| Not a tracker evaluation study — pick one and hold it fixed | One detector (yolo11n) and one tracker (ByteTrack) held fixed everywhere. The CSRT baseline and the multi-model vocabulary comparison are dropped from the claims. The tracker is now measured *under* the conditions rather than *against* another tracker (§3.7). |
| Turn every claim into a plot; report per-trial | Every claim in §3 has a figure. All curves draw each sequence as a thin line under the pooled mean; `per_trial_summary.csv` and `leak_per_trial.csv` carry the per-sequence numbers. |
| Sweep the confidence threshold before claiming the detector stops reporting | Detection now runs once at conf = 0.001 and every threshold is derived offline. The claim did not survive as stated (§3.2). |
| Run the occlusion condition | Implemented and run as a fourth condition, same protocol (§3.4). |
| Add one VLM check | A local VLM names the target crop free-form; compared against the detector on the same crop (§3.5). |
| Measure the privacy outcome | §3.6 — the measurement design is described in §2.3. |
| Privacy-leak direction out of scope | Dropped. Nothing here builds a hiding system or looks for shadows and reflections. |

---

## 1. Setup

Held fixed for every experiment in this report:

| | |
|---|---|
| Detector | `yolo11n`, operating threshold conf = 0.25 |
| Tracker | ByteTrack (`bytetrack.yaml`) |
| Data | 32 OTB sequences, ground-truth box on every frame |
| Conditions | motion blur, Gaussian blur, brightness, occlusion |
| Severity 0 | always the identity, so every sweep carries its own clean baseline |

Scoring is **target-centric**: on every frame the only thing scored is the annotated target, against its ground-truth box, class-agnostically at IoU ≥ 0.5. This differs from the progress report, which scored every object in the frame against the model's own clean detections. Target-centric scoring is what makes the privacy question answerable — the ground-truth box tells us where the target is *even on frames where the detector reports nothing*, which is exactly the case we care about.

**The clean baseline is itself a result.** On undegraded frames the detector covers the target on only **46.5%** of frames. A filter that hides what it detects is therefore already missing over half its frames before any degradation is applied.

---

## 2. Measurement design

### 2.1 Confidence is recorded, not thresholded

Detection runs once per frame at conf = 0.001, and every operating threshold is derived afterwards from the recorded confidences. This costs about 20× less than re-running detection per threshold, and it makes a question askable that a fixed threshold cannot answer: when the detector "misses" the target, is there no evidence, or is there evidence below the cutoff?

Each frame therefore falls into one of three states:

- **detected** — a box covers the target at conf ≥ 0.25
- **below cutoff** — a box covers the target, but under 0.25
- **no box** — nothing covers the target even at 0.001

### 2.2 Blur severity is normalized by target size

A 15-pixel blur kernel is nothing on a 300-pixel target and fatal on a 30-pixel one, so raw severity is not comparable across sequences. Every frame records the target's size in pixels (√area), and blur severity is also reported as *severity ÷ target size*.

### 2.3 The two-sided measurement

For every crop, at the same frame and the same severity:

- **D(s)** — did the filter fire? (the detector covers the target at conf ≥ 0.25)
- **R(s)** — is the target still identifiable, to something that is not the detector?
- **leak(s) = P(D missed **and** R readable)**

Readability is measured by two detector-independent oracles so that neither carries the claim alone:

**VLM (primary).** A local vision-language model (`qwen3.5`, via ollama) is shown the target crop and asked to name the object free-form, at temperature 0. The answer is matched to the sequence's truth label through a synonym list. Free-form naming is used deliberately: there is no fixed label set to guess from, and "unknown" is an answer the model actually gives.

**CLIP (corroborating).** `ViT-B-32` (`laion2b_s34b_b79k`), used two ways — zero-shot naming over the sequence label set, and cosine similarity to the clean crop rescaled between two controls: the clean crop (ceiling) and *the same crop with the target blanked out and the background left intact* (floor). The floor is what a crop scores from context alone, with none of the target's own information.

Both oracles see exactly the crop the detector failed on. Neither has access to the detector's output.

---

## 3. Results

### 3.1 Blur severity is only meaningful relative to target size

![Figure 2 — blur curves split by target size](figures_out/fig2_by_target_size.png)

![Figure 3 — raw vs size-normalized blur severity](figures_out/fig3_size_normalized.png)

*Figures 2 and 3.* At a fixed 15 px motion blur, the fraction of clean-frame detections that survive depends almost entirely on how big the target is:

| Target size | Detection rate retained vs clean |
|---|---|
| < 40 px | **0.04** |
| 40–80 px | 0.47 |
| 80–160 px | 0.84 |
| ≥ 160 px | **0.95** |

The same kernel destroys small targets and barely touches large ones. Normalizing severity by √(target area) collapses the size-split curves substantially (Fig 3, lower row). **"Blur is catastrophic" is not a property of blur; it is a property of blur relative to target size.**

### 3.2 The detector does not stop reporting — the threshold stops listening

![Figure 5 — detected / below cutoff / no box](figures_out/fig5_confidence_fate.png)

*Figures 5 and 6.* The progress report claimed the failure mode is missed objects rather than false alarms. Swept across thresholds, that claim splits into two different mechanisms:

| Condition, max severity | detected | below cutoff | no box at all |
|---|---|---|---|
| Motion blur, 31 px | 0.109 | **0.466** | 0.424 |
| Gaussian blur, σ = 12 | 0.004 | 0.298 | **0.699** |
| Occlusion, fully covered | 0.109 | 0.730 | 0.161 |

Under heavy **motion blur** the detector still puts a box on the target in nearly half of all frames — the signal survives and the 0.25 cutoff discards it. Under heavy **Gaussian blur** the target is genuinely gone in 70% of frames. These are opposite mechanisms, and the progress report reported them as one claim.

One caveat that matters for interpretation: at full occlusion the detector still places a low-confidence box on the grey rectangle. **"Localized below the cutoff" is therefore not evidence that the target survived** — which is precisely why readability has to be measured by something other than the detector.

### 3.3 Exposure is benign, and asymmetric

![Figure 4 — exposure asymmetry](figures_out/fig4_exposure_asymmetry.png)

*Figure 4.* Against a clean baseline of 0.465, detection falls to **0.432** at 0.2× and **0.356** at 3.0×. Over-exposure costs roughly twice what under-exposure costs, and both are far milder than blur. Clipping highlights to white is irreversible; darkening preserves the ordering of intensities.

### 3.4 Occlusion (new condition)

![Figure 1 — detection rate vs severity, per condition](figures_out/fig1_rate_vs_severity.png)

*Figures 1, 2, L1.* Detection falls steeply and early: by 45% of the target covered it is already at 0.180, against a clean 0.478. Occlusion is the only condition whose severity is already normalized by object size, and the only one where the leak rate has a clear peak (§3.6).

### 3.5 Vocabulary, not visibility

![Figure L4 — vocabulary gap on clean frames](leak_figures_out/figL4_vocabulary_gap.png)

*Figure L4.* On **clean, undegraded** frames:

- the detector covers the target on **47.8%** of frames
- the VLM names the target correctly on **67.0%**

The gap is concentrated, not diffuse. Fraction of clean frames where the detector reports nothing but the VLM names the target correctly:

| Sequence | Rate |
|---|---|
| Couple | 1.00 |
| Dudek | 0.93 |
| Girl | 0.86 |
| Jumping | 0.75 |
| Freeman4 | 0.75 |

For these sequences the detector's failure is not that the image is unreadable — a different model reads it fine. **The failure is the class vocabulary and the confidence threshold, before any degradation is applied.**

### 3.6 The privacy outcome

![Figure L1 — D vs R with the leak zone shaded](leak_figures_out/figL1_D_vs_R.png)

![Figure L2 — hidden / leaked / unreadable anyway](leak_figures_out/figL2_outcome_composition.png)

![Figure L3 — one readable frame is enough](leak_figures_out/figL3_attacker_one_frame.png)

*Figures L1, L2, L3.* Across 26,316 crops (7,004 with a VLM judgement) over 32 sequences:

**The leak rate barely moves.** It sits between 0.21 and 0.28 across almost every condition and severity, and is **0.236 overall**. Degrading the video does not make the target safer, because D and R fall *together*. Roughly one frame in four is a leak regardless of what is done to the image.

**Occlusion has a danger band.** At 45% covered, D = 0.180 while the VLM still names the target 55.3% of the time, so **leak peaks at 0.413** — enough occlusion to break the detector, nowhere near enough to hide anything. Only near-total occlusion reduces the leak (0.058 at fully covered), and only because by then the target really is gone.

**Gaussian blur is the one condition that protects.** At σ = 12, D = 0.015 and R = 0.218, with **78.2% of frames missed *and* unreadable**. The degradation did the hiding, not the filter. Motion blur never reaches that state — at 31 px, R is still 0.316 and 67.5% of frames are safe misses, but the leak rate stays at 0.223.

**One readable frame is enough.** Per sequence, `P(at least one leaked frame)` runs **0.16 – 0.69**, against a per-frame mean of ~0.24 — the mean understates exposure by two to three times. The sequences that leak most are exactly the ones where the detector was already blind on clean video (Dudek 0.87, Girl 0.71, BlurFace 0.66, Couple 0.56).

### 3.7 Does adding a tracker help?

![Figure T1 — detector alone vs detector + ByteTrack](tracker_figures_out/figT1_det_vs_track.png)

*Figures T1 and T2.* A privacy filter is normally run with a tracker on top, and the obvious hope is that association bridges the frames the detector misses — carrying a box through a gap on motion rather than fresh evidence. Measured over 113,700 tracked frames (32 sequences, the first 200 consecutive frames of each, ByteTrack held fixed):

| | detector alone | detector + ByteTrack |
|---|---|---|
| Target coverage, clean frames | 0.412 | **0.232** |
| Target coverage, all severities | 0.262 | **0.159** |
| Leak rate (CLIP oracle) | 0.411 | **0.497** |

**Adding the tracker makes the filter strictly worse.** It never once helps and frequently hurts:

- Frames where the detector missed but the tracker covered the target: **0 out of 113,700**.
- Frames where the detector covered the target but the tracker did not: **10.3%**.

The first number is structural, not empirical, and should be read as such. ByteTrack as exposed by Ultralytics emits a box only for a track that matched a detection on the current frame; it does not output the Kalman prediction for an unmatched track. A tracked box therefore exists only where a detection already exists, so **this tracker cannot bridge a detection gap even in principle**. A configuration that emitted predictions for unmatched tracks, or a single-object tracker that re-detects from appearance, could behave differently — that was not tested here and the claim is limited accordingly.

The second number is the empirical part, and it is the real finding: the tracker actively loses ground the detector had already won. The followed track drifts onto a different object, and the filter then covers the wrong thing. ID switching is not the mechanism — the median run has **0** switches — so the loss comes from the initial lock landing on a neighbouring track and holding it. The damage concentrates in sequences with several similar objects or a small target: BlurCar2 loses 0.755 of its clean coverage, Crowds 0.705, Human4 0.650, Bolt 0.515.

For the research question this closes off the obvious mitigation. **The filter's exposure is a detection problem, and association on top of a detector does not reduce it.**

---

## 4. Answer to the research question

**Mostly yes, and the leak is remarkably insensitive to the degradation.**

Filter failure and target destruction are separable, and the measurement separates them. Across every condition tested, about one frame in four is a genuine leak — the filter missed and the target was still nameable by an independent observer. That rate is close to flat in severity, because degrading an image removes the detector's evidence and the observer's evidence at nearly the same rate.

Two exceptions matter, and they point in opposite directions:

1. **Heavy Gaussian blur genuinely protects.** It is the only condition that pushes the target into "missed *and* unreadable" for the large majority of frames. If protection is the goal, destroying the information beats detecting-and-covering it.
2. **Partial occlusion is the worst case.** Around 45% coverage the filter has already failed while the target remains plainly readable — the single most dangerous operating point measured.

Adding a tracker does not help. Over 113,700 tracked frames it covered the target on **zero** frames the detector had missed, while losing 10.3% of the frames the detector had found, because the followed track drifts onto a neighbouring object. Association on top of a detector cannot repair a detection failure.

The most consequential result is that the largest leaks do not come from degradation at all. On clean, undegraded video the detector already misses over half of the target frames, and for several sequences a VLM names a target the detector never reports even once. **A privacy filter built on a fixed-vocabulary detector at a fixed confidence threshold leaks primarily because of what it cannot name, not because of what it cannot see.** Since an observer needs one readable frame and the filter needs all of them, that asymmetry is decisive.

---

## 5. Limitations

- **The two readability oracles agree on only 68% of crops.** R is reported as VLM-primary with CLIP corroborating, not as a single settled measurement. A human study would be the proper arbiter and was out of scope.
- **CLIP zero-shot has an inflated floor.** 17 of 32 sequences have `person` as the target, so a guesser that always answers "person" scores ≈ 0.56. Figure L6 draws that reference line. This is not a cosmetic caveat: under the CLIP oracle the leak rate *rises* with severity (to 0.51 at 31 px motion blur) rather than staying flat, but only because CLIP's naming rate never falls far below the majority-guess line — at that severity it is 0.59, essentially chance. The CLIP leak curve should not be read as a measurement of readability at high severity, which is why the VLM is the primary oracle and every headline number in §3.6 comes from it.
- **The CLIP cosine floor is only valid for occlusion.** Blur and exposure degrade the background as well as the target, so a corrupted crop can score below its own context-only floor. The continuous CLIP curve is therefore reported for occlusion only.
- **Readability is judged by models, not people.** The VLM is a stand-in for an observer, and its 67% clean-frame accuracy is a ceiling on what can be claimed.
- **Five sequences** (BlurOwl, Deer, Football, Jump, ClifBar) score zero on both oracles even on clean frames. These are not leaks; they are targets nothing in the pipeline recognises, and they pull the pooled clean rates down.
- **The tracker pass is not numerically comparable to §3.6.** It scores the first 200 consecutive frames of each sequence (association needs temporal continuity) rather than frames sampled across the whole sequence, and it uses the CLIP oracle rather than the VLM. Both choices shift the absolute rates — clean coverage reads 0.412 there against 0.478 in §3.6. The detector-vs-tracker comparison inside §3.7 is like-for-like; the numbers should not be carried across sections.
- **Occlusion is synthetic** — a flat grey rectangle covering a fixed fraction of the target box from one side. Real occluders have texture and structure, and the detector may respond differently to them.
- **Pseudo-ground-truth studies from the earlier work** (`video_robustness.py`, `failure_sweep.py`) measure degradation from a clean reference, not absolute accuracy, and are not comparable to the numbers here.

---

## 6. Reproducing

```bash
python3 target_sweep.py --stride 5          # per-frame detection sweep  (103,428 rows)
python3 make_figures.py                     # figures 1-7 + per-trial tables
python3 leak_measure.py --stride 20 --vlm   # D vs R vs leak             (26,316 crops)
python3 make_leak_figures.py                # figures L1-L6 + leak tables
python3 tracker_leak.py --max-frames 200    # fixed-tracker pass   (113,700 frames)
python3 make_tracker_figures.py             # figures T1-T2 + tracker table
```

| Output | Contents |
|---|---|
| `target_sweep_out/per_frame.csv` | one row per sequence × frame × condition × severity |
| `figures_out/` | figures 1–7, `per_trial_summary.csv`, `knees.csv` |
| `leak_out/per_crop.csv` | detector and both readability oracles, per crop |
| `leak_figures_out/` | figures L1–L6, `leak_summary.csv`, `leak_per_trial.csv` |
| `tracker_out/per_frame_tracked.csv` | detection vs tracking coverage, per frame |
| `tracker_figures_out/` | figures T1–T2, `tracker_summary.csv` |

## Figure index

| Figure | Shows |
|---|---|
| 1 | Detection rate vs severity, per condition, per-sequence trials |
| 2 | Blur curves split by target size in pixels |
| 3 | Raw vs size-normalized blur severity |
| 4 | Under- vs over-exposure asymmetry |
| 5 | Detected / below cutoff / no box, per severity |
| 6 | Detection rate vs confidence threshold, per severity |
| 7 | Detections per frame as the target is lost |
| L1 | D vs R with the leak zone shaded |
| L2 | Every frame as hidden / leaked / unreadable anyway |
| L3 | P(≥1 leaked frame) vs per-frame mean, and per sequence |
| L4 | Vocabulary gap on clean frames |
| L5 | Oracle validation: VLM vs CLIP |
| L6 | Full-coverage CLIP view with the majority-guess reference |
| T1 | Detector alone vs detector + ByteTrack, per condition |
| T2 | Per-sequence coverage on clean video, and leak rate by condition |
