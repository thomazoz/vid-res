const pptxgen = require("pptxgenjs");
const R = "/Users/thomasrizk/Desktop/vid res/";

const INK="12233A", PAPER="FFFFFF", BODY="2B3A4A", MUTED="6B7C8C",
      TEAL="2A9D8F", BLUE="3D5A80", LEAK="E76F51", ICE="EAF0F4", ICE2="D9E4EC";
const HF="Cambria", BF="Calibri";
const W=13.333, H=7.5, M=0.62;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Thomas Rizk";
pres.title  = "Degradation, Recognition, and Visual Privacy";

const sh = (o={}) => Object.assign({type:"outer", color:"1B2A3A", blur:14, offset:3, angle:90, opacity:0.16}, o);

function head(s, kicker, title, titleColor=INK){
  s.addText(kicker.toUpperCase(), {x:M, y:0.42, w:W-2*M, h:0.26, isTextBox:true, margin:0,
    fontFace:BF, fontSize:11, bold:true, charSpacing:2.2, color:LEAK});
  s.addText(title, {x:M, y:0.70, w:W-2*M, h:0.72, isTextBox:true, margin:0,
    fontFace:HF, fontSize:33, bold:true, color:titleColor});
}

function fig(s, path, x, y, w, ar){
  s.addImage({path:R+path, x, y, w, h:w/ar, shadow:sh({blur:16, offset:4, opacity:0.20})});
  return y + w/ar;
}

function tile(s, x, y, w, h, big, label, color){
  s.addShape(pres.ShapeType.roundRect, {x, y, w, h, rectRadius:0.09, fill:{color:ICE}, line:{color:ICE2, width:1}});
  s.addText(big, {x, y:y+0.14, w, h:0.62, isTextBox:true, align:"center", margin:0,
    fontFace:HF, fontSize:31, bold:true, color:color});
  s.addText(label, {x:x+0.12, y:y+0.76, w:w-0.24, h:0.42, isTextBox:true, align:"center", margin:0,
    fontFace:BF, fontSize:11, color:MUTED});
}

function card(s, x, y, w, h, n, title, bodyTxt, accent){
  s.addShape(pres.ShapeType.roundRect, {x, y, w, h, rectRadius:0.10, fill:{color:PAPER}, line:{color:ICE2, width:1}, shadow:sh({blur:10, offset:2, opacity:0.10})});
  s.addShape(pres.ShapeType.ellipse, {x:x+0.28, y:y+0.28, w:0.46, h:0.46, fill:{color:accent}});
  s.addText(n, {x:x+0.28, y:y+0.33, w:0.46, h:0.36, isTextBox:true, align:"center", margin:0,
    fontFace:HF, fontSize:16, bold:true, color:PAPER});
  s.addText(title, {x:x+0.86, y:y+0.30, w:w-1.10, h:0.42, isTextBox:true, margin:0,
    fontFace:HF, fontSize:17, bold:true, color:INK});
  s.addText(bodyTxt, {x:x+0.30, y:y+0.92, w:w-0.60, h:h-1.20, isTextBox:true, margin:0,
    fontFace:BF, fontSize:13, color:BODY, lineSpacing:18});
}

/* 1 — title */
let s = pres.addSlide(); s.background = {color:INK};
s.addShape(pres.ShapeType.ellipse, {x:10.6, y:-1.5, w:5.2, h:5.2, fill:{color:"1B3350"}});
s.addShape(pres.ShapeType.ellipse, {x:11.9, y:4.7, w:3.0, h:3.0, fill:{color:"1B3350"}});
s.addText("Degradation, Recognition,\nand Visual Privacy", {x:M, y:2.05, w:9.4, h:1.9, isTextBox:true, margin:0,
  fontFace:HF, fontSize:42, bold:true, color:PAPER, lineSpacing:48});
s.addText("When a privacy filter fails, does the target actually leak?", {x:M, y:4.05, w:9.4, h:0.5, isTextBox:true, margin:0,
  fontFace:BF, fontSize:17, italic:true, color:"BCCBD8"});
s.addText([{text:"Thomas Rizk", options:{bold:true, color:PAPER}},
           {text:"   ·   Supervisor: Salam Tabet", options:{color:"8FA6B8"}}],
  {x:M, y:6.35, w:9.4, h:0.34, isTextBox:true, margin:0, fontFace:BF, fontSize:13});
s.addNotes("Final presentation. The study started as 'when does a tracker fail' and is now framed around a single privacy question.");

/* 2 — the question */
s = pres.addSlide(); s.background = {color:INK};
s.addText("THE RESEARCH QUESTION", {x:M, y:1.5, w:W-2*M, h:0.3, isTextBox:true, margin:0,
  fontFace:BF, fontSize:12, bold:true, charSpacing:2.4, color:LEAK});
s.addText("When degradation causes a detector-based privacy filter to miss an object, is that object still identifiable in the frame?",
  {x:M, y:2.05, w:11.4, h:2.0, isTextBox:true, margin:0, fontFace:HF, fontSize:34, bold:true, color:PAPER, lineSpacing:44});
s.addText("A missed frame is a leak only if the target is still readable in it. If the degradation that defeated the detector also destroyed the target, nothing leaked — the degradation did the hiding by itself.",
  {x:M, y:4.55, w:10.6, h:1.1, isTextBox:true, margin:0, fontFace:BF, fontSize:15, color:"BCCBD8", lineSpacing:24});
s.addText("The progress report measured only one side of this.", {x:M, y:5.85, w:10.6, h:0.4, isTextBox:true, margin:0,
  fontFace:BF, fontSize:14, italic:true, color:LEAK});
s.addNotes("Everything in the talk exists to answer this one question.");

/* 3 — what changed */
s = pres.addSlide();
head(s, "Responding to the review", "What changed since the progress report");
const items = [
 ["Setup", "One detector, one tracker, held fixed. No tracker comparison.", TEAL],
 ["Evidence", "Every claim has a figure. Per-trial, not just aggregates.", BLUE],
 ["Thresholds", "Swept before claiming the detector goes silent.", LEAK],
 ["Occlusion", "Implemented and run as a fourth condition.", TEAL],
 ["VLM", "A VLM names the crop; compared to the detector.", BLUE],
 ["Privacy", "The outcome measured, not just detection.", LEAK],
];
items.forEach((it,i)=>{
  const x = M + (i%2)*(6.2), y = 1.72 + Math.floor(i/2)*1.62;
  s.addShape(pres.ShapeType.ellipse, {x, y:y+0.06, w:0.44, h:0.44, fill:{color:it[2]}});
  s.addText(String(i+1), {x, y:y+0.11, w:0.44, h:0.34, isTextBox:true, align:"center", margin:0,
    fontFace:HF, fontSize:15, bold:true, color:PAPER});
  s.addText(it[0], {x:x+0.62, y:y+0.02, w:5.2, h:0.34, isTextBox:true, margin:0, fontFace:HF, fontSize:17, bold:true, color:INK});
  s.addText(it[1], {x:x+0.62, y:y+0.40, w:5.2, h:0.78, isTextBox:true, margin:0, fontFace:BF, fontSize:13, color:BODY, lineSpacing:18});
});
s.addText("The privacy-leak / shadow direction was dropped as out of scope.",
  {x:M, y:6.62, w:11.0, h:0.36, isTextBox:true, margin:0, fontFace:BF, fontSize:13, italic:true, color:MUTED});

/* 4 — setup */
s = pres.addSlide();
head(s, "Setup", "One pipeline, held fixed");
tile(s, M,      1.70, 2.75, 1.36, "32",   "OTB sequences", INK);
tile(s, M+2.95, 1.70, 2.75, 1.36, "103k", "per-frame sweep rows", TEAL);
tile(s, M+5.90, 1.70, 2.75, 1.36, "26k",  "crops with readability", BLUE);
tile(s, M+8.85, 1.70, 2.75, 1.36, "114k", "tracked frames", LEAK);
s.addText([
 {text:"Detector ", options:{bold:true}}, {text:"yolo11n at conf 0.25", options:{}}, {text:"\n", options:{breakLine:true}},
 {text:"Tracker ", options:{bold:true}}, {text:"ByteTrack", options:{}}, {text:"\n", options:{breakLine:true}},
 {text:"Conditions ", options:{bold:true}}, {text:"motion blur · Gaussian blur · brightness · occlusion", options:{}}, {text:"\n", options:{breakLine:true}},
 {text:"Severity 0 ", options:{bold:true}}, {text:"is always the identity, so every sweep carries its own clean baseline", options:{}},
], {x:M, y:3.42, w:6.6, h:1.9, isTextBox:true, margin:0, fontFace:BF, fontSize:14, color:BODY, lineSpacing:26});

s.addShape(pres.ShapeType.roundRect, {x:M+7.05, y:3.36, w:4.55, h:2.55, rectRadius:0.10,
  fill:{color:PAPER}, line:{color:LEAK, width:2}, shadow:sh({blur:10, offset:2, opacity:0.10})});
s.addText("The clean baseline is already a result", {x:M+7.32, y:3.60, w:4.0, h:0.7, isTextBox:true, margin:0,
  fontFace:HF, fontSize:16, bold:true, color:INK});
s.addText("46.5%", {x:M+7.32, y:4.28, w:4.0, h:0.66, isTextBox:true, margin:0,
  fontFace:HF, fontSize:34, bold:true, color:LEAK});
s.addText("of undegraded frames have the target covered. The filter misses over half its frames before anything is degraded.",
  {x:M+7.32, y:4.96, w:4.0, h:0.86, isTextBox:true, margin:0, fontFace:BF, fontSize:12, color:BODY, lineSpacing:16});
s.addText("Scoring is target-centric: only the annotated target, against its ground-truth box, class-agnostic at IoU ≥ 0.5.",
  {x:M, y:6.35, w:11.4, h:0.4, isTextBox:true, margin:0, fontFace:BF, fontSize:13, italic:true, color:MUTED});
s.addNotes("Target-centric scoring is what makes the privacy question answerable: the GT box says where the target is even when the detector reports nothing.");

/* 5 — measurement design */
s = pres.addSlide();
head(s, "Method", "Measuring both sides of the same frame");
card(s, M, 1.70, 3.72, 2.55, "D", "Did the filter fire?",
  "The detector covers the target at conf ≥ 0.25.", TEAL);
card(s, M+3.94, 1.70, 3.72, 2.55, "R", "Is it still readable?",
  "A VLM names the crop free-form (primary); CLIP corroborates.", BLUE);
card(s, M+7.88, 1.70, 3.72, 2.55, "!", "Did it leak?",
  "leak = P(filter missed AND target still readable).", LEAK);
s.addText("Both oracles see exactly the crop the detector failed on. Neither can see the detector's output.",
  {x:M, y:4.55, w:11.4, h:0.4, isTextBox:true, margin:0, fontFace:BF, fontSize:14, color:BODY});
s.addText([
 {text:"Detection runs once at conf = 0.001", options:{bold:true}},
 {text:" and every operating threshold is derived offline — about 20× cheaper, and it makes a question askable that a fixed threshold cannot answer: when the detector misses, is there no evidence, or evidence below the cutoff?", options:{}},
], {x:M, y:5.20, w:11.4, h:1.0, isTextBox:true, margin:0, fontFace:BF, fontSize:14, color:BODY, lineSpacing:22});
s.addNotes("R is VLM-primary, CLIP corroborating. The two agree on 68% of crops — reported as a limitation, never as one number.");

/* 6 — blur x size */
s = pres.addSlide();
head(s, "Finding 1", "Blur severity is meaningless without target size");
fig(s, "figures_out/fig2_by_target_size.png", M, 1.62, 8.2, 3.19);
s.addShape(pres.ShapeType.roundRect, {x:M+8.5, y:1.62, w:3.1, h:2.60, rectRadius:0.10,
  fill:{color:ICE}, line:{color:ICE2, width:1}});
s.addText("At a fixed 15 px kernel,\ndetections retained vs clean", {x:M+8.72, y:1.80, w:2.7, h:0.66, isTextBox:true, margin:0,
  fontFace:BF, fontSize:11, color:MUTED, lineSpacing:15});
[["< 40 px","0.04",LEAK],["40–80","0.47",BODY],["80–160","0.84",BODY],["≥ 160 px","0.95",TEAL]].forEach((r,i)=>{
  s.addText(r[0], {x:M+8.72, y:2.52+i*0.40, w:1.5, h:0.32, isTextBox:true, margin:0, fontFace:BF, fontSize:13, color:BODY});
  s.addText(r[1], {x:M+10.2, y:2.52+i*0.40, w:1.2, h:0.32, isTextBox:true, margin:0, align:"right",
    fontFace:HF, fontSize:15, bold:true, color:r[2]});
});
s.addText("The same kernel destroys small targets and barely touches large ones. “Blur is catastrophic” is not a property of blur — it is a property of blur relative to target size.",
  {x:M, y:5.55, w:11.4, h:0.86, isTextBox:true, margin:0, fontFace:BF, fontSize:15, color:BODY, lineSpacing:24});

/* 7 — threshold */
s = pres.addSlide();
head(s, "Finding 2", "The threshold stops listening, not the detector");
fig(s, "figures_out/fig5_confidence_fate.png", M, 1.66, 12.09, 3.88);
s.addText([
 {text:"Motion blur, 31 px: ", options:{bold:true, color:INK}},
 {text:"47% of frames still carry a box on the target below the 0.25 cutoff; only 42% are genuinely gone.   ", options:{color:BODY}},
 {text:"Gaussian blur, σ = 12: ", options:{bold:true, color:INK}},
 {text:"70% truly gone.", options:{color:BODY}},
], {x:M, y:5.05, w:11.4, h:0.7, isTextBox:true, margin:0, fontFace:BF, fontSize:14, lineSpacing:22});
s.addText("These are opposite mechanisms. The progress report reported them as one claim.",
  {x:M, y:5.80, w:11.4, h:0.4, isTextBox:true, margin:0, fontFace:BF, fontSize:15, bold:true, color:LEAK});
s.addText("Caveat: at full occlusion the detector still boxes the grey rectangle — “below cutoff” is not evidence the target survived. That is why readability needs a second, independent measurement.",
  {x:M, y:6.32, w:11.4, h:0.66, isTextBox:true, margin:0, fontFace:BF, fontSize:12, italic:true, color:MUTED, lineSpacing:16});

/* 8 — exposure */
s = pres.addSlide();
head(s, "Finding 3", "Lighting is benign, and asymmetric");
fig(s, "figures_out/fig4_exposure_asymmetry.png", M, 1.70, 7.7, 2.63);
s.addText("Against a clean baseline of 0.465:", {x:M+8.05, y:1.86, w:3.6, h:0.34, isTextBox:true, margin:0,
  fontFace:BF, fontSize:13, color:MUTED});
tile(s, M+8.05, 2.32, 1.72, 1.22, "0.432", "at 0.2× (dark)", BLUE);
tile(s, M+9.92, 2.32, 1.72, 1.22, "0.356", "at 3.0× (bright)", LEAK);
s.addText("Over-exposure costs about twice what under-exposure costs. Clipping highlights to white is irreversible; darkening preserves the ordering of intensities.",
  {x:M+8.05, y:3.72, w:3.6, h:1.1, isTextBox:true, margin:0, fontFace:BF, fontSize:12, color:BODY, lineSpacing:17});
s.addText("Both are far milder than blur — the progress report’s one claim that survived unchanged.",
  {x:M, y:4.80, w:7.7, h:0.5, isTextBox:true, margin:0, fontFace:BF, fontSize:14, color:BODY});

/* 9 — vocabulary */
s = pres.addSlide();
head(s, "Finding 4", "The filter already fails on clean video");
fig(s, "figures_out/../leak_figures_out/figL4_vocabulary_gap.png", M, 1.66, 8.0, 2.70);
s.addShape(pres.ShapeType.roundRect, {x:M+8.30, y:1.66, w:3.30, h:2.96, rectRadius:0.10,
  fill:{color:ICE}, line:{color:ICE2, width:1}});
s.addText("On clean, undegraded frames", {x:M+8.52, y:1.86, w:2.9, h:0.3, isTextBox:true, margin:0,
  fontFace:BF, fontSize:11, color:MUTED});
s.addText("47.8%", {x:M+8.52, y:2.20, w:2.9, h:0.5, isTextBox:true, margin:0, fontFace:HF, fontSize:26, bold:true, color:TEAL});
s.addText("detector covers the target", {x:M+8.52, y:2.68, w:2.9, h:0.3, isTextBox:true, margin:0, fontFace:BF, fontSize:11, color:BODY});
s.addText("67.0%", {x:M+8.52, y:3.10, w:2.9, h:0.5, isTextBox:true, margin:0, fontFace:HF, fontSize:26, bold:true, color:BLUE});
s.addText("VLM names it correctly", {x:M+8.52, y:3.58, w:2.9, h:0.3, isTextBox:true, margin:0, fontFace:BF, fontSize:11, color:BODY});
s.addText("Couple 1.00 · Dudek 0.93 · Girl 0.86\nfraction of clean frames the detector never reports but the VLM names",
  {x:M+8.52, y:3.98, w:2.9, h:0.6, isTextBox:true, margin:0, fontFace:BF, fontSize:10.5, color:MUTED, lineSpacing:14});
s.addText("The failure is the class vocabulary and the confidence threshold — not the image. A different model reads these frames fine.",
  {x:M, y:4.90, w:11.4, h:0.5, isTextBox:true, margin:0, fontFace:BF, fontSize:15, bold:true, color:LEAK});
s.addText("This is the largest single source of leakage in the study, and it exists before any degradation is applied.",
  {x:M, y:5.44, w:11.4, h:0.4, isTextBox:true, margin:0, fontFace:BF, fontSize:14, color:BODY});

/* 10 — D vs R */
s = pres.addSlide();
head(s, "The measurement", "Detection falls faster than readability");
fig(s, "leak_figures_out/figL1_D_vs_R.png", M, 1.66, 12.09, 3.75);
s.addText("The shaded gap between the two curves is where privacy actually leaks: the filter has failed, and the target is still nameable.",
  {x:M, y:5.20, w:11.4, h:0.5, isTextBox:true, margin:0, fontFace:BF, fontSize:15, color:BODY});
s.addText("Occlusion opens the widest gap. Gaussian blur closes it — both curves fall together.",
  {x:M, y:5.76, w:11.4, h:0.4, isTextBox:true, margin:0, fontFace:BF, fontSize:14, bold:true, color:LEAK});

/* 11 — outcome composition */
s = pres.addSlide();
head(s, "Finding 5", "Degrading the video does not make the target safer");
fig(s, "leak_figures_out/figL2_outcome_composition.png", M, 1.62, 9.1, 3.85);
s.addShape(pres.ShapeType.roundRect, {x:M+9.40, y:1.62, w:2.20, h:2.36, rectRadius:0.10,
  fill:{color:PAPER}, line:{color:LEAK, width:2}});
s.addText("0.236", {x:M+9.52, y:2.00, w:1.96, h:0.62, isTextBox:true, align:"center", margin:0,
  fontFace:HF, fontSize:30, bold:true, color:LEAK});
s.addText("overall leak rate\n\nroughly 1 frame in 4, at almost any severity", {x:M+9.62, y:2.62, w:1.76, h:1.2, isTextBox:true,
  align:"center", margin:0, fontFace:BF, fontSize:11, color:BODY, lineSpacing:15});
s.addText([
 {text:"Why it stays flat: ", options:{bold:true, color:INK}},
 {text:"degradation removes the detector’s evidence and an observer’s evidence at about the same rate.", options:{color:BODY}},
], {x:M, y:4.62, w:11.4, h:0.46, isTextBox:true, margin:0, fontFace:BF, fontSize:14.5});
s.addText([
 {text:"Two exceptions.   ", options:{bold:true, color:INK}},
 {text:"Gaussian blur at σ=12 is the only condition that protects — 78% of frames are missed AND unreadable.   Partial occlusion at 45% is the worst case: leak peaks at 0.413, enough to break the detector and nowhere near enough to hide anything.", options:{color:BODY}},
], {x:M, y:5.16, w:11.4, h:1.0, isTextBox:true, margin:0, fontFace:BF, fontSize:14, lineSpacing:21});

/* 12 — one frame */
s = pres.addSlide();
head(s, "Finding 6", "The filter needs every frame; an observer needs one");
fig(s, "leak_figures_out/figL3_attacker_one_frame.png", M+1.55, 1.60, 8.3, 1.78);
s.addText("Per sequence, P(at least one leaked frame) runs 0.16 – 0.69 against a per-frame mean of ~0.24 — the mean understates exposure by two to three times.",
  {x:M, y:6.30, w:11.4, h:0.6, isTextBox:true, margin:0, fontFace:BF, fontSize:14.5, color:BODY, lineSpacing:22});

/* 13 — tracker */
s = pres.addSlide();
head(s, "Finding 7", "Adding a tracker makes the filter strictly worse");
fig(s, "tracker_figures_out/figT1_det_vs_track.png", M, 1.62, 12.09, 3.75);
s.addText([
 {text:"0 of 113,700", options:{bold:true, color:LEAK}},
 {text:"  frames rescued (detector missed → tracker covered)          ", options:{color:BODY}},
 {text:"10.3%", options:{bold:true, color:LEAK}},
 {text:"  lost (detector covered → tracker did not)", options:{color:BODY}},
], {x:M, y:5.10, w:11.4, h:0.44, isTextBox:true, margin:0, fontFace:BF, fontSize:14.5});
s.addText("The zero is structural, not empirical: ByteTrack emits a box only for a track that matched a detection this frame, so it cannot bridge a gap even in principle. The empirical half is the 10.3% loss — the followed track drifts onto a neighbouring object. Median ID switches per run: 0.",
  {x:M, y:5.62, w:11.4, h:0.9, isTextBox:true, margin:0, fontFace:BF, fontSize:13, color:BODY, lineSpacing:19});
s.addNotes("Be explicit in the talk that the zero is a property of how ByteTrack reports tracks, not a surprising empirical result. A tracker emitting Kalman predictions for unmatched tracks could behave differently — untested.");

/* 14 — the answer */
s = pres.addSlide(); s.background = {color:INK};
s.addText("THE ANSWER", {x:M, y:0.85, w:W-2*M, h:0.3, isTextBox:true, margin:0,
  fontFace:BF, fontSize:12, bold:true, charSpacing:2.4, color:LEAK});
s.addText("Mostly yes — and the leak is almost insensitive to the degradation.",
  {x:M, y:1.35, w:11.4, h:1.15, isTextBox:true, margin:0, fontFace:HF, fontSize:30, bold:true, color:PAPER, lineSpacing:38});
[["About one frame in four is a genuine leak, across nearly every condition and severity.", TEAL],
 ["Heavy Gaussian blur genuinely protects; partial occlusion is the worst operating point measured.", BLUE],
 ["Association on top of a detector cannot repair a detection failure.", LEAK]].forEach((t,i)=>{
  const y = 2.60 + i*0.62;
  s.addShape(pres.ShapeType.ellipse, {x:M+0.02, y:y+0.09, w:0.20, h:0.20, fill:{color:t[1]}});
  s.addText(t[0], {x:M+0.44, y, w:10.9, h:0.44, isTextBox:true, margin:0, fontFace:BF, fontSize:15, color:"D5E0EA"});
});
s.addShape(pres.ShapeType.roundRect, {x:M, y:4.68, w:11.4, h:1.72, rectRadius:0.12, fill:{color:"1B3350"}});
s.addText("A privacy filter built on a fixed-vocabulary detector leaks primarily because of what it cannot name, not because of what it cannot see.",
  {x:M+0.42, y:4.94, w:10.6, h:0.86, isTextBox:true, margin:0, fontFace:HF, fontSize:21, bold:true, color:PAPER, lineSpacing:29});
s.addText("Since an observer needs one readable frame and the filter needs all of them, that asymmetry is decisive.",
  {x:M+0.42, y:5.82, w:10.6, h:0.36, isTextBox:true, margin:0, fontFace:BF, fontSize:13.5, italic:true, color:"9FB4C6"});

/* 15 — limitations */
s = pres.addSlide();
head(s, "Honesty", "What these numbers cannot carry");
const lims = [
 ["Oracle agreement is 68%", "Readability is VLM-primary with CLIP corroborating — never one settled number."],
 ["CLIP has an inflated floor", "17 of 32 targets are “person”, so always-guessing scores 0.56. Its leak curve rises with severity only because its naming never falls below that line. No headline number depends on it."],
 ["Readability is judged by models", "The VLM stands in for an observer; its 67% clean accuracy is a ceiling on what can be claimed. A human study would be the proper arbiter."],
 ["The tracker pass isn’t comparable to the leak section", "Different frame sample and different oracle. The detector-vs-tracker comparison inside it is like-for-like."],
 ["Occlusion is synthetic", "A flat grey rectangle from one side. Real occluders have texture and structure."],
];
lims.forEach((l,i)=>{
  const y = 1.66 + i*1.00;
  s.addShape(pres.ShapeType.ellipse, {x:M+0.02, y:y+0.13, w:0.18, h:0.18, fill:{color:LEAK}});
  s.addText(l[0], {x:M+0.42, y, w:3.9, h:0.66, isTextBox:true, margin:0, fontFace:HF, fontSize:14.5, bold:true, color:INK});
  s.addText(l[1], {x:M+4.40, y:y+0.02, w:7.0, h:0.86, isTextBox:true, margin:0, fontFace:BF, fontSize:12.5, color:BODY, lineSpacing:17});
});
s.addText("Five sequences (BlurOwl, Deer, Football, Jump, ClifBar) score zero on both oracles even on clean frames — not leaks, just targets nothing in the pipeline recognises.",
  {x:M, y:6.72, w:11.4, h:0.4, isTextBox:true, margin:0, fontFace:BF, fontSize:12, italic:true, color:MUTED});

pres.writeFile({fileName:"/Users/thomasrizk/Desktop/vid res/FINAL_PRESENTATION.pptx"})
  .then(f=>console.log("wrote", f));
