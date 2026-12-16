"""Template for plugging your own classifier into the pipeline.

Run the app with:

    PCB_CLASSIFIER="examples/model_stub:classify" streamlit run app.py

or from Python:

    from pcbinspect.pipeline import InspectionConfig, inspect_pair
    cfg = InspectionConfig(classifier_spec="examples/model_stub:classify")

`classify` receives one DefectContext per finding and returns
(class_name, confidence) or a dict. Use the class names listed in
pcbinspect.classify.CLASSES so the report and the scoring agree.

What the context gives you:
    ctx.features     merged region: bbox, area_px, peak_diff, mean_diff,
                     polarity ("added" / "missing" / "mixed"), elongation,
                     minor_px, extent, n_parts, parts
    ctx.parts        each fragment with its own test_hsv / golden_hsv
    ctx.test_bgr     the board under test (BGR), full frame
    ctx.golden_bgr   the golden board, already warped onto the test frame
    ctx.absdiff      the difference image (uint8)
    ctx.area_frac    region area as a fraction of the frame

A real model would crop ctx.test_bgr to the region, resize to its input size,
and return its own label. This stub shows the shape of the answer and leaves
the decision to the built-in heuristic.
"""

from pcbinspect.classify import HeuristicClassifier

_FALLBACK = HeuristicClassifier()


def classify(ctx):
    # Replace this with your model. Until then, defer to the built-in rules.
    name, confidence, note = _FALLBACK.classify(ctx)
    return {"class": name, "confidence": confidence, "note": f"stub: {note}"}
