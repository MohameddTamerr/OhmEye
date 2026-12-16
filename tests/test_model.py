"""Checks that his model is the one running, and that his pipeline runs.

    python3 tests/test_model.py

Every number printed here comes from an actual run.
"""

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pcbinspect import ohmeye_model as om  # noqa: E402
from pcbinspect.ohmeye import load_model  # noqa: E402
from pcbinspect.pipeline import InspectionConfig, inspect_pair  # noqa: E402

MODEL = os.path.join(ROOT, "models", "random_forest_t10_bg.joblib")
EX = os.path.join(ROOT, "examples")


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def main():
    check(os.path.exists(MODEL), f"model file present: {MODEL}")
    model, info = load_model(MODEL)
    print(f"     {info['estimator']}, {info['n_features_in']} features, "
          f"{info['n_estimators']} trees, depth {info['max_depth']}")
    check(info["n_features_in"] == 674, "model wants 674 features")
    check("background" in info["classes"], f"model has a background class: {info['classes']}")
    check(len(info["classes"]) == 7, "seven classes (six defects + background)")
    check(not info["warnings"], "loaded without a scikit-learn version warning")

    # the feature function really builds 674 dims on a real crop
    img = cv2.imread(os.path.join(EX, "golden.png"))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(g.shape, np.uint8)
    mask[100:140, 100:150] = 255
    box = (100, 100, 50, 40, 2000)
    f = om.extract_features(om.crop_square(g, box), om.crop_square(g, box),
                            om.crop_square(mask, box), 50, 40)
    check(f.shape == (674,), f"extract_features returns 674 dims (got {f.shape})")
    check(om.PATCH_SIZE == 64, "PATCH_SIZE is 64")
    check(om.BEST == dict(min_thr=10, use_otsu=False, k_open=3, k_close=9), "BEST params as his")

    golden = cv2.imread(os.path.join(EX, "golden.png"))
    test = cv2.imread(os.path.join(EX, "test.png"))

    # identity control: the same board must produce nothing
    res_id = inspect_pair(golden, golden.copy(), InspectionConfig(model_path=MODEL))
    check(res_id.candidates == 0, f"identity control: 0 candidates (got {res_id.candidates})")
    check(res_id.verdict == "PASS", f"identity control verdict PASS (got {res_id.verdict})")

    # two injected changes must come back as two candidates, labelled by his model
    t2 = golden.copy()
    cv2.line(t2, (400, 300), (470, 305), (170, 170, 175), 6)
    cv2.circle(t2, (700, 500), 9, (10, 12, 10), -1)
    res2 = inspect_pair(golden, t2, InspectionConfig(model_path=MODEL))
    check(res2.candidates == 2, f"two injected changes give 2 candidates (got {res2.candidates})")
    check(len(res2.findings) + res2.dropped_background == res2.candidates,
          "every candidate is either kept or counted as background")
    check(all(f.class_source == "his Random Forest" for f in res2.findings),
          "labels come from his model, not the rules")
    for f in res2.findings:
        print(f"     F{f.index:02d} {f.class_name} {f.confidence:.3f} at ({f.x},{f.y})")

    # the bundled pair, through his pipeline
    res = inspect_pair(golden, test, InspectionConfig(model_path=MODEL))
    print(f"     example pair: {res.candidates} candidates, {res.dropped_background} background, "
          f"{len(res.findings)} findings {res.counts()}")
    check(res.candidates > 0, "his pipeline found candidates on the example pair")
    check(len(res.findings) + res.dropped_background == res.candidates,
          "background accounting adds up on the example pair")
    check(res.board is not None, "his aligned board is what the report draws")
    check(all(0.0 <= f.confidence <= 1.0 for f in res.findings), "confidences are probabilities")

    # turning the model off must fall back to the diff stage + rules
    off = inspect_pair(golden, test, InspectionConfig())
    check(all(f.class_source != "his Random Forest" for f in off.findings),
          "model off: classes come from the heuristic")
    print("all checks passed")


if __name__ == "__main__":
    main()
