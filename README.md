# OhmEye

A PCB defect inspection app. Upload one board photo and OhmEye looks for a
matching reference in `data/PCB_USED`. It marks potential defects with numbered
boxes and shows the results in an inspection report.

```
pip install -r requirements.txt
streamlit run app.py
```

Upload a photo and select **Inspect board**, or select **Try example** to see
a synthetic board inspection. If there is no confident match, add a known-good
photo of the same board under **Inspection settings**. Choose a classifier there,
or on the main screen when multiple trained models are available.

## The flow

1. **Align.** ORB keypoints, restricted to the board fiducials when it can find
   them, then verified. Two transforms are proposed (fiducial-restricted and
   full-frame ORB) and the one that actually lays the golden board over the test
   board wins, measured by the overlay residual. ECC is the fallback when the
   board is too plain to match. Without this step the whole thing is noise: a
   half-pixel error lights up every pad edge as a defect.
2. **Difference.** Both plates are blurred, locally normalised (each pixel is
   divided by its own neighbourhood average, which cancels vignetting and lamp
   angle), converted to Lab, and differenced per channel. The largest channel
   difference wins. Greyscale alone is not enough: a black part on green
   soldermask is almost the same brightness as the mask, so a missing part
   nearly vanishes in grey and is obvious in colour.
3. **Threshold and filter.** A pixel counts when its difference is above the
   threshold. Connected components smaller than the minimum area are dropped.
4. **Merge.** Fragments whose boxes are within the merge gap become one finding,
   so the report reads one defect per line instead of one per bright speck. The
   fragments are kept, because the classifier needs them.
5. **Classify.** A pluggable step. See below.
6. **Verdict.** FAIL when any finding is critical, REVIEW when only major or
   review findings exist, PASS when there are none, UNRELIABLE when the plates
   did not align.

Both controls are live: drag the threshold or the minimum area and the board
redraws.

## What it can and cannot classify on its own

The built-in heuristic reads what the difference can show: metal where there was
soldermask, soldermask where there was a part, a thin line, a mark that moved
from one end of a part to the other. From that it names:

| class | how it is inferred |
| --- | --- |
| solder bridge | bright metal joining two features that were separate, elongated |
| missing component | substrate exposed where the golden had a part |
| tombstone | metal standing on one half, empty footprint on the other |
| insufficient solder | less metal than the golden joint |
| excess solder | compact metal over an existing joint |
| scratch | long, thin, few pixels wide |
| wrong polarity | a polarity mark lost at one end and gained at the other |

It **cannot** name a wrong part, a wrong value, a reversed diode that kept its
dot, a lifted lead, or anything that needs the BOM or a part library. It also
cannot tell you why a class fired beyond the short note it prints. Those cases
need your own model, which plugs in two ways:

```python
# 1. a callable
from pcbinspect.pipeline import InspectionConfig
cfg = InspectionConfig(classifier_spec="examples/model_stub:classify")
```

or in the app:

```
PCB_CLASSIFIER="examples/model_stub:classify" streamlit run app.py
```

```json
// 2. a sidecar, per finding id, written by your model or a reviewer
{ "F02": { "class": "tombstone", "confidence": 0.92 } }
```

The callable receives a `DefectContext` with the test patch, the warped golden
patch, the difference, the merged region's features and its fragments. See
`examples/model_stub.py`.

## His Random Forest (the model that drives the report)

The classifier that ships turned on is his trained model, not the heuristic.
`models/random_forest_t10_bg.joblib` (2,932,417 bytes, from his Drive folder) is
a `RandomForestClassifier` with `n_features_in_ = 674` and
`classes_ = [background, missing_hole, mouse_bite, open_circuit, short, spur,
spurious_copper]`. It was pickled by **scikit-learn 1.6.1**, and
`requirements.txt` pins that exact version: a pickle loaded by another minor
version warns that it may decode wrong, which is the kind of thing that works on
one machine and silently fails on another.

With it on, the app does not run the diff stage at all. It runs his pipeline,
ported verbatim from his notebook in `pcbinspect/ohmeye_model.py`:

```
register_to_template -> segment_defects -> make_mask(**BEST) -> localize_defects
    -> crop_square (greyscale test, greyscale template, mask; scale 1.6, INTER_AREA)
    -> extract_features (674: HOG 324 + HOG(absdiff) 324 + LBP 10 + shape 7 + change 9)
    -> model.predict / model.predict_proba
    -> drop the candidates it calls "background"
```

`BEST = dict(min_thr=10, use_otsu=False, k_open=3, k_close=9)`, `PATCH_SIZE = 64`,
`MIN_AREA = 30`, all as in his code. His pipeline warps the board under test onto
the template, so the boxes are in the template's frame and the report draws his
aligned image, not the raw test plate.

Two honest notes about the port:

- `preprocess_pcb` was not in the code he sent (it lives in an earlier notebook
  cell) and `register_to_template` calls `preprocess_pcb(template)[2]`. The port
  supplies the greyscale copy in that slot, which is the image ORB detects on.
  Nothing downstream depends on it: the homography is applied to the original
  test image and the features come from greyscale crops of the original template
  and the aligned test.
- The sliders in **Inspection settings** belong to the built-in diff stage. With his model
  on, his constants are used and the sliders are inert; the Technique block says
  so.

### What it actually says on the bundled example pair

Executed, not estimated: 20 candidates, 1 called background, 19 findings
(short 14, open_circuit 3, spur 2) at confidences 0.25 to 0.40, verdict FAIL.
One candidate is 1012x616 px, about 30% of the frame, because his mask floor of
10 keeps 50.8% of the board on this pair: the two synthetic plates are lit
differently and his pipeline has no illumination normalisation, so the median
difference over the board is 10 and the closing kernel fuses the survivors into
one blob. His training pairs were already registered and lit the same way.

Controls that show the wiring is sound rather than the numbers: the same board
against itself gives 0 candidates and a max difference of 0, and the same board
with two injected changes gives exactly 2 candidates, 0 dropped as background.
So the pipeline runs; what it is being fed is a synthetic render, not the
DeepPCB-style patches it was trained on. On his own data the numbers are
whatever his notebook reports, not these.

Turn off **Use the Random Forest** in **Inspection settings** to get the diff stage and the heuristic
back; if his pipeline raises, the app falls back on its own and says why.

## Measured results

Real numbers, from the synthetic pair in `examples/`, not placeholders. The test
board is the same board rotated 1.1 degrees, scaled 1.025, shifted, lit
differently and noised, so alignment has work to do. Seven defects are injected
before that transform, and the ground truth boxes are transformed with the same
matrix, so they are exact.

```
python tools/make_synthetic_board.py --out examples --seed 7
python tools/evaluate.py --examples examples
```

| seed | findings | detection P | detection R | class match | position error |
| --- | --- | --- | --- | --- | --- |
| 7 | 7 | 1.00 | 1.00 | 7/7 | 1.84 px mean, 4.50 max |
| 3 | 7 | 1.00 | 1.00 | 7/7 | 1.79 px mean, 4.53 max |
| 11 | 7 | 1.00 | 1.00 | 7/7 | 1.82 px mean, 4.03 max |
| 23 | 8 | 1.00 | 1.00 | 7/7 | 4.31 px mean, 21.97 max |
| 41 | 7 | 1.00 | 1.00 | 7/7 | 1.89 px mean, 4.53 max |

Read this honestly: the heuristic was tuned against this board design, the
defects are strong and well separated, and one image is one image. Perfect
scores on one synthetic pair say the pipeline works end to end; they do not say
it will score 1.0 on your production line. Expect false positives on real boards
where silk print, lighting hotspots or board warp exceed the tolerance, and tune
the threshold and minimum area per board family.

Matching rule for the scores: IoU at or above 0.25, or either box's centre inside
the other. A prediction inside a truth box that already matched is counted as
part of that defect, not as a false positive, because one defect can differ in
two places (a polarity dot lost here, gained there). That count is reported
separately as `absorbed_multi_blob`.

## Files

```
app.py                     Streamlit UI: plates, technique controls, report
pcbinspect/align.py        fiducial detection, ORB + ECC candidates, scoring
pcbinspect/diff.py         local normalisation, Lab difference, threshold, merge
pcbinspect/classify.py     heuristic rules, model hook, sidecar, pairing passes
pcbinspect/pipeline.py     inspect_pair(): the whole run, verdict and impression
pcbinspect/render.py       annotated board, magnified tiles, difference plate
pcbinspect/score.py        precision and recall against ground truth
pcbinspect/types.py        Alignment, Finding, Inspection
pcbinspect/ohmeye_model.py his notebook, ported verbatim (features, mask, boxes)
pcbinspect/ohmeye.py       loads his pickle, runs his pipeline, wraps the findings
models/random_forest_t10_bg.joblib   his trained model (674 features, 7 classes)
tests/test_model.py        checks the pickle and his pipeline end to end
tools/make_synthetic_board.py   renders a board pair and exact ground truth
tools/evaluate.py               runs the pipeline and scores it
tools/screenshots.py            drives the app in Chrome and captures the UI
tools/screenshot_model.py       the same, with his model driving the report
tools/ohmeye_probe.py           prints what his pipeline and model say, unwired
examples/                       golden.png, test.png, ground_truth.json, hooks
```

## Limits worth knowing

- **Registration is the whole game.** On a real photo of a board, expect to
  raise the threshold and pre-blur, or the pad edges will fire. The overlay
  residual in the Technique block tells you how good the alignment was; above
  about 20, treat the findings with suspicion.
- **Same lighting, same distance.** Local normalisation handles a lot, but a
  different lamp angle changes specular highlights on solder, and those become
  findings.
- **No 3D understanding.** A tilted or lifted part shows as a shape change, not
  as a lift.
- **The scale is not measured.** Positions in mm need `mm per px`, which comes
  from the ground truth file or **Inspection settings**. Nothing infers it from the image.
- **The heuristic is not a model.** It is a set of rules with confidences between
  0.15 and 0.60 on purpose. A real model should replace it, not sit beside it.
