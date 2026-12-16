"""His trained Random Forest, driving the inspection.

This module is the only place that knows about his notebook: the pipeline calls
`run_model_inspection` when a model file is configured, and gets back the same
`Inspection` object the built-in diff stage produces.

Everything that decides a box or a label lives in `ohmeye_model.py`, which is
his code ported verbatim. Nothing here improves it: it loads the pickle, runs
his `register_to_template` -> `segment_defects` -> `make_mask(**BEST)` ->
`localize_defects` -> `extract_features` -> `model.predict/predict_proba`
chain, drops what the model calls background, and wraps the survivors in the
app's Finding type so the report can draw them.

Boxes come back in the template's pixel frame, because his pipeline warps the
board under test onto the template (`aligned`). That is why the report draws
`Inspection.board` (his aligned image) instead of the raw test plate.
"""

from __future__ import annotations

import os
import time
import warnings
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np

from . import ohmeye_model as om
from .types import Alignment, Finding, Inspection

BACKGROUND = "background"


@lru_cache(maxsize=4)
def _load_cached(path: str, mtime: float):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = __import__("joblib").load(path)
    msgs = sorted({str(w.message).strip() for w in caught})
    return model, msgs


def load_model(path: str):
    """Load the pickle and report what it says about itself."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"no model file at {path}")
    model, msgs = _load_cached(path, os.path.getmtime(path))
    classes = [str(c) for c in getattr(model, "classes_", [])]
    info = {
        "path": path,
        "bytes": os.path.getsize(path),
        "estimator": type(model).__name__,
        "n_features_in": int(getattr(model, "n_features_in_", 0) or 0),
        "classes": classes,
        "has_background": BACKGROUND in classes,
        "n_estimators": getattr(model, "n_estimators", None),
        "max_depth": getattr(model, "max_depth", None),
        "warnings": msgs,
    }
    if info["n_features_in"] != 674:
        raise ValueError(
            f"model wants {info['n_features_in']} features, his extract_features "
            f"builds 674: this is not the model for this feature function"
        )
    if not hasattr(model, "predict_proba"):
        raise ValueError("model has no predict_proba, confidence would be invented")
    return model, info


def _finding_from_box(index, box, diff, signed, mask, proba_row, classes):
    x, y, w, h, area = box
    x, y, w, h = int(x), int(y), int(w), int(h)
    region = diff[y:y + h, x:x + w]
    peak = float(region.max()) if region.size else 0.0
    mean = float(region.mean()) if region.size else 0.0
    sregion = signed[y:y + h, x:x + w]
    s_mean = float(sregion.mean()) if sregion.size else 0.0
    order = np.argsort(proba_row)[::-1]
    label = str(classes[int(order[0])])
    conf = float(proba_row[int(order[0])])
    runner_up = (str(classes[int(order[1])]), float(proba_row[int(order[1])])) \
        if len(order) > 1 else ("", 0.0)
    note = f"p={conf:.2f}; next {runner_up[0]} {runner_up[1]:.2f}"
    return Finding(
        index=index,
        x=x, y=y, w=w, h=h,
        cx=x + w / 2.0, cy=y + h / 2.0,
        area_px=int(area),
        peak_diff=peak,
        mean_diff=mean,
        polarity="added" if s_mean > 0 else "missing",
        elongation=max(w, h) / max(1.0, min(w, h)),
        extent=float(area) / max(1.0, float(w * h)),
        class_name=label,
        confidence=round(conf, 3),
        class_source="his Random Forest",
        note=note,
    )


def run_model_inspection(
    golden: np.ndarray,
    test: np.ndarray,
    model_path: str,
    drop_background: bool = True,
) -> Inspection:
    """His pipeline end to end, with his model as the classifier."""
    t0 = time.perf_counter()
    model, info = load_model(model_path)

    aligned, valid = om.register_to_template(golden, test)
    diff, _binary, _closed, seg_thr = om.segment_defects(golden, aligned, valid)
    otsu = cv2.threshold(diff[valid > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    mask = om.make_mask(diff, otsu, **om.BEST)
    boxes = om.localize_defects(mask)

    tpl_g = cv2.cvtColor(golden, cv2.COLOR_BGR2GRAY)
    tst_g = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    signed = tst_g.astype(np.float32) - tpl_g.astype(np.float32)

    findings, dropped, dims = [], 0, set()
    for box in boxes:
        x, y, w, h, _area = box
        feats = om.extract_features(
            om.crop_square(tst_g, box), om.crop_square(tpl_g, box),
            om.crop_square(mask, box), w, h,
        ).reshape(1, -1)
        dims.add(feats.shape[1])
        proba = model.predict_proba(feats)[0]
        label = str(model.classes_[int(np.argmax(proba))])
        if drop_background and label == BACKGROUND:
            dropped += 1
            continue
        findings.append(
            _finding_from_box(len(findings) + 1, box, diff, signed, mask, proba, model.classes_)
        )

    findings.sort(key=lambda f: (f.y, f.x))
    for i, f in enumerate(findings, start=1):
        f.index = i

    crit = [f for f in findings if f.severity == "critical"]
    if not findings:
        verdict = "PASS"
        impression = (
            f"His model called every candidate background ({dropped} dropped). "
            "Nothing to report on this board."
        )
    elif crit:
        verdict = "FAIL"
        names = sorted({f.class_name for f in crit})
        impression = (
            f"{len(findings)} finding(s), {len(crit)} critical ({', '.join(names)}). "
            f"His Random Forest classified them; {dropped} candidate(s) were called background."
        )
    else:
        verdict = "REVIEW"
        impression = (
            f"{len(findings)} finding(s), none critical, {dropped} candidate(s) dropped as "
            "background. Send for visual review before the board ships."
        )

    al = Alignment(
        method="his ORB + RANSAC (test -> template)",
        ok=True,
        note="ported register_to_template; boxes are in the template frame",
    )
    insp = Inspection(
        findings=findings,
        alignment=al,
        threshold=float(om.BEST["min_thr"]),
        min_area=int(om.MIN_AREA),
        verdict=verdict,
        impression=impression,
        diff=diff,
        warped_golden=golden,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    insp.board = aligned
    insp.dropped_background = dropped
    insp.candidates = len(boxes)
    insp.model_info = info
    insp.model_note = (
        f"his pipeline: otsu {otsu:.0f} ignored, min_thr {om.BEST['min_thr']}, "
        f"open {om.BEST['k_open']}, close {om.BEST['k_close']}, "
        f"segment floor {seg_thr}, feature dims {sorted(dims) or 'none'}"
    )
    return insp
