"""Probe: run his pipeline (ported verbatim) on the example plates and print
what the model actually says. Nothing here is wired into the app yet.
"""

import sys
import time

import cv2
import joblib
import numpy as np

sys.path.insert(0, "/downloads/app/pcb-inspector")

from pcbinspect import ohmeye_model as om  # noqa: E402

EX = "/downloads/app/pcb-inspector/examples"
MODEL = "/downloads/random_forest_t10_bg.joblib"

tpl = cv2.imread(f"{EX}/golden.png")
test = cv2.imread(f"{EX}/test.png")
print("golden", tpl.shape, "test", test.shape)

t0 = time.perf_counter()
aligned, valid = om.register_to_template(tpl, test)
print(f"align ok  {time.perf_counter() - t0:.2f}s  valid px {int((valid > 0).sum())}")

diff, binary, closed, thr = om.segment_defects(tpl, aligned, valid)
otsu = cv2.threshold(diff[valid > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
print(f"segment_defects thr {thr}  otsu {otsu:.1f}  max diff {int(diff.max())}")

mask = om.make_mask(diff, otsu, **om.BEST)
boxes = om.localize_defects(mask)
print(f"his candidates (BEST mask, min area {om.MIN_AREA}): {len(boxes)}")

tpl_g = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
tst_g = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

model = joblib.load(MODEL)
print("model", type(model).__name__, "n_features_in_", model.n_features_in_,
      "classes_", list(model.classes_))

rows = []
dims = set()
t0 = time.perf_counter()
for b in boxes:
    x, y, w, h, _ = b
    f = om.extract_features(om.crop_square(tst_g, b), om.crop_square(tpl_g, b),
                            om.crop_square(mask, b), w, h).reshape(1, -1)
    dims.add(f.shape[1])
    proba = model.predict_proba(f)[0]
    k = int(np.argmax(proba))
    rows.append({"box": (x, y, w, h), "label": model.classes_[k],
                 "conf": float(proba[k]), "proba": proba})
elapsed = time.perf_counter() - t0
print(f"feature dims {dims}; {len(rows)} candidates in {elapsed:.2f}s")

bg = [r for r in rows if r["label"] == "background"]
keep = [r for r in rows if r["label"] != "background"]
print(f"background dropped: {len(bg)} / {len(rows)}   kept: {len(keep)}")

from collections import Counter  # noqa: E402

print("labels kept:", Counter(r["label"] for r in keep).most_common())
print("all labels:", Counter(r["label"] for r in rows).most_common())

print("\nkept findings (x, y, w, h) label conf  top-3")
for r in sorted(keep, key=lambda r: -r["conf"]):
    x, y, w, h = r["box"]
    top = sorted(zip(model.classes_, r["proba"]), key=lambda kv: -kv[1])[:3]
    print(f"  ({x:4d},{y:4d},{w:3d},{h:3d})  {r['label']:<16} {r['conf']:.3f}  "
          + " ".join(f"{c}={p:.2f}" for c, p in top))

# how many of the 7 injected defects did his candidate set even cover?
import json  # noqa: E402

gt = json.load(open(f"{EX}/ground_truth.json"))
print("\nground truth coverage (IoU>0.2 against his candidates):")
for g in gt["defects"]:
    gx, gy, gw, gh = g["bbox"]
    best = 0.0
    for r in rows:
        x, y, w, h = r["box"]
        s = om.iou((x, y, x + w, y + h), (gx, gy, gx + gw, gy + gh))
        best = max(best, s)
    print(f"  {g['id']} {g['class']:<20} best IoU {best:.2f}")

# what the app's own diff stage finds, for comparison
from pcbinspect.pipeline import InspectionConfig, inspect_pair  # noqa: E402

cfg = InspectionConfig(threshold=30.0, min_area=40)
t0 = time.perf_counter()
app_res = inspect_pair(tpl, test, cfg)
print(f"\napp diff stage: {len(app_res.findings)} findings in {time.perf_counter()-t0:.2f}s, "
      f"verdict {app_res.verdict}")
print("app classes:", app_res.counts())
