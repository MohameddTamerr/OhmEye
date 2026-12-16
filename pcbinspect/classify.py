"""Per-defect classification, kept pluggable.

Three sources, in priority order:

1. A model of your own: pass a callable (or set PCB_CLASSIFIER="module:fn") that
   receives a DefectContext and returns (class_name, confidence) or a dict.
2. A sidecar file: JSON/CSV mapping finding id ("F03") to a class, written by
   whatever model or human reviewed the run.
3. The built-in heuristic: geometry, polarity and local colour only.

The heuristic reads what the diff can actually show: metal where there was
soldermask, soldermask where there was a part, a thin line, a mark that moved
from one end of a part to the other. It cannot read a component's printed
marking or check a part against its BOM, so "wrong polarity" is only inferred
from a displaced polarity dot and a real wrong part needs a model.
"""

from __future__ import annotations

import csv
import importlib
import json
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

CLASSES = [
    "solder bridge",
    "missing component",
    "tombstone",
    "insufficient solder",
    "excess solder",
    "wrong polarity",
    "scratch",
    "unclassified change",
]


@dataclass
class DefectContext:
    """Everything a classifier is allowed to look at for one finding."""

    test_bgr: np.ndarray
    golden_bgr: np.ndarray
    absdiff: np.ndarray
    signed: np.ndarray
    features: dict  # merged region, from diff.find_blobs
    test_hsv: np.ndarray  # mean HSV inside the region
    golden_hsv: np.ndarray
    area_frac: float  # region area / frame area
    parts: list = field(default_factory=list)  # fragments, each with its own hsv


def _mean_hsv(img, x, y, w, h, absdiff, peak, mask=None) -> np.ndarray:
    fh, fw = absdiff.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(3, np.float32)
    if mask is None:
        mask = absdiff[y0:y1, x0:x1] >= max(1.0, peak * 0.35)
        if mask.sum() < 4:
            mask = np.ones((y1 - y0, x1 - x0), bool)
    patch = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    vals = patch[mask]
    if vals.size == 0:
        return np.zeros(3, np.float32)
    return vals.mean(axis=0).astype(np.float32)


def build_context(test_bgr, golden_bgr, absdiff, signed, features) -> DefectContext:
    x, y, w, h = features["x"], features["y"], features["w"], features["h"]
    peak = features["peak_diff"]
    fh, fw = absdiff.shape

    parts = []
    for p in features.get("parts", []):
        q = dict(p)
        q["test_hsv"] = _mean_hsv(test_bgr, p["x"], p["y"], p["w"], p["h"], absdiff, p["peak_diff"])
        q["golden_hsv"] = _mean_hsv(golden_bgr, p["x"], p["y"], p["w"], p["h"], absdiff, p["peak_diff"])
        parts.append(q)

    return DefectContext(
        test_bgr=test_bgr,
        golden_bgr=golden_bgr,
        absdiff=absdiff,
        signed=signed,
        features=features,
        test_hsv=_mean_hsv(test_bgr, x, y, w, h, absdiff, peak),
        golden_hsv=_mean_hsv(golden_bgr, x, y, w, h, absdiff, peak),
        area_frac=float(features["area_px"]) / float(max(fh * fw, 1)),
        parts=parts,
    )


# --- colour vocabulary -------------------------------------------------------

def _is_metal(hsv) -> bool:
    """Bright and desaturated: solder, bare copper, a tin-plated pad."""
    return float(hsv[2]) >= 105 and float(hsv[1]) <= 90


def _is_soldermask(hsv) -> bool:
    """Green-ish and mid-dark: the substrate showing through."""
    h, s, v = float(hsv[0]), float(hsv[1]), float(hsv[2])
    return 30 <= h <= 95 and s >= 45 and 30 <= v <= 165


def _is_dark(hsv) -> bool:
    return float(hsv[2]) < 85


def _halves_hsv(ctx: DefectContext) -> tuple:
    """Mean HSV of both halves of the region, split along its long side.

    Returns (test_first, test_second, golden_first, golden_second).
    """
    f = ctx.features
    x, y, w, h = f["x"], f["y"], f["w"], f["h"]
    peak = f["peak_diff"]
    if w >= h:
        boxes = [(x, y, w // 2, h), (x + w // 2, y, w - w // 2, h)]
    else:
        boxes = [(x, y, w, h // 2), (x, y + h // 2, w, h - h // 2)]
    out = []
    for img in (ctx.test_bgr, ctx.golden_bgr):
        out.append([_mean_hsv(img, bx, by, bw, bh, ctx.absdiff, peak) for bx, by, bw, bh in boxes])
    return out[0][0], out[0][1], out[1][0], out[1][1]


class HeuristicClassifier:
    """Rules over geometry, polarity and colour. No part knowledge."""

    name = "heuristic"

    def classify(self, ctx: DefectContext) -> tuple:
        f = ctx.features
        elong = float(f["elongation"])
        minor = float(f["minor_px"])
        extent = float(f["extent"])
        aspect = max(f["w"], f["h"]) / max(1.0, min(f["w"], f["h"]))

        test_metal = _is_metal(ctx.test_hsv)
        test_mask = _is_soldermask(ctx.test_hsv)
        golden_metal = _is_metal(ctx.golden_hsv)
        golden_mask = _is_soldermask(ctx.golden_hsv)

        # 1. Long and thin: a scratch through mask, or a gouged trace.
        if elong >= 4.5 and minor <= 8.0 and aspect >= 3.0:
            return "scratch", 0.55, f"thin ({minor:.1f} px wide, {elong:.1f}:1)"

        # 2. A part standing on one end: metal on one half, empty footprint on
        # the other, where the golden board had the part lying flat.
        if aspect >= 1.8 and ctx.area_frac >= 2e-4 and elong >= 1.9:
            ta, tb, ga, gb = _halves_hsv(ctx)
            raised_first = _is_metal(ta) and _is_soldermask(tb) and not _is_soldermask(gb)
            raised_second = _is_metal(tb) and _is_soldermask(ta) and not _is_soldermask(ga)
            if raised_first or raised_second:
                return ("tombstone", 0.50,
                        "footprint empty on one side, metal standing on the other")

        # 3. Substrate where a part used to be: the part is gone.
        if test_mask and not golden_mask and extent >= 0.40 and ctx.area_frac >= 2e-4:
            return "missing component", 0.55, "component footprint empty, substrate exposed"

        # 4. Bright metal where the golden had none.
        if test_metal and not golden_metal:
            if elong >= 1.6 and minor <= 20.0:
                return "solder bridge", 0.60, "metal joins two features that were separate"
            if ctx.area_frac <= 1.5e-4 and extent >= 0.5:
                return ("unclassified change", 0.25,
                        "small bright mark appeared on a dark part")
            return "excess solder", 0.45, "compact metal over a joint"

        # 5. Metal gone where the golden had a joint.
        if golden_metal and not test_metal:
            if ctx.area_frac <= 1.5e-4 and extent >= 0.5:
                return ("unclassified change", 0.25,
                        "small bright mark disappeared from a dark part")
            return "insufficient solder", 0.40, "less metal than the golden joint"

        if f["polarity"] == "missing" and minor <= 20 and elong < 3.0:
            return "insufficient solder", 0.35, "metal reduced against the golden joint"

        if _is_dark(ctx.test_hsv):
            return "unclassified change", 0.20, "dark change, needs review"

        return "unclassified change", 0.15, "no class inferred from geometry or colour"


def pair_tombstones(findings: list) -> list:
    """A raised part can split into two findings; relabel the pair."""
    for a in findings:
        if a.class_name != "excess solder":
            continue
        for b in findings:
            if b is a or b.class_name != "missing component":
                continue
            reach = max(a.w, a.h, b.w, b.h) * 2.2
            if abs(a.cx - b.cx) <= reach and abs(a.cy - b.cy) <= reach:
                a.class_name, a.confidence = "tombstone", 0.45
                a.note = "raised part beside an empty footprint"
                b.class_name, b.confidence = "tombstone", 0.45
                b.note = "empty footprint beside a raised part"
    return findings


def pair_polarity_marks(findings: list) -> list:
    """A polarity dot that vanished at one end and appeared at the other.

    The two marks are small, compact, on the same horizontal line, and separated
    by a few mark-widths. That is a part placed the other way round, so the two
    findings become one: the part is rotated.
    """
    def small_compact(f) -> bool:
        return f.area_px <= 260 and f.extent >= 0.45 and f.elongation <= 2.2

    used = set()
    for i, a in enumerate(findings):
        if i in used or a.class_name != "unclassified change" or a.polarity != "added":
            continue
        if not small_compact(a):
            continue
        for j, b in enumerate(findings):
            if j <= i or j in used or b.polarity != "missing":
                continue
            if b.class_name not in ("unclassified change", "insufficient solder"):
                continue
            if not small_compact(b):
                continue
            mx = max(a.w, a.h, b.w, b.h)
            dx = abs(a.cx - b.cx)
            dy = abs(a.cy - b.cy)
            if dy > 0.7 * mx + 4:
                continue
            if not (1.5 * mx <= dx <= 8.0 * mx):
                continue
            a.class_name, a.confidence = "wrong polarity", 0.50
            a.note = "marking moved: mark added at one end, lost at the other"
            a.merge_with = b
            used.add(i)
            used.add(j)
            break
    out = []
    for i, f in enumerate(findings):
        if i in used and f.class_name != "wrong polarity":
            continue
        out.append(f)
    return out


# --- pluggable model hooks ---------------------------------------------------

class CallableClassifier:
    """Wraps a function that decides the class of one finding."""

    def __init__(self, fn: Callable, name: str = "model"):
        self.fn = fn
        self.name = name

    def classify(self, ctx: DefectContext) -> tuple:
        out = self.fn(ctx)
        if isinstance(out, dict):
            return (
                str(out.get("class", "unclassified change")),
                float(out.get("confidence", 0.8)),
                str(out.get("note", "model")),
            )
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            return str(out[0]), float(out[1]), str(out[2]) if len(out) > 2 else "model"
        if isinstance(out, str):
            return out, 0.8, "model"
        raise ValueError("classifier must return a class, a (class, confidence) pair, or a dict")


def load_callable(spec: str) -> Callable:
    """Load 'module:function' or '/path/to/file.py:function'."""
    if ":" not in spec:
        raise ValueError("classifier spec must look like 'module:function'")
    target, attr = spec.rsplit(":", 1)
    if target.endswith(".py"):
        import importlib.util
        import sys

        spec_obj = importlib.util.spec_from_file_location("pcb_user_classifier", target)
        if spec_obj is None or spec_obj.loader is None:
            raise ImportError(f"cannot load {target}")
        mod = importlib.util.module_from_spec(spec_obj)
        sys.modules["pcb_user_classifier"] = mod
        spec_obj.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    return getattr(mod, attr)


def classifier_from_spec(spec: str) -> CallableClassifier:
    return CallableClassifier(load_callable(spec), name=spec)


def load_sidecar(path: str) -> dict:
    """Read {finding_id: class} from JSON or CSV."""
    if path.lower().endswith(".csv"):
        out = {}
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                key = (row.get("id") or row.get("finding") or "").strip().upper()
                if key:
                    out[key] = {
                        "class": (row.get("class") or row.get("label") or "").strip(),
                        "confidence": float(row.get("confidence") or 0.9),
                    }
        return out
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    out = {}
    for key, val in raw.items():
        if isinstance(val, str):
            out[str(key).upper()] = {"class": val, "confidence": 0.9}
        else:
            out[str(key).upper()] = {
                "class": val.get("class", "unclassified change"),
                "confidence": float(val.get("confidence", 0.9)),
            }
    return out


def apply_sidecar(findings: list, mapping: dict, source: str = "model") -> list:
    for f in findings:
        hit = mapping.get(f"F{f.index:02d}") or mapping.get(str(f.index))
        if hit and hit.get("class") in CLASSES:
            f.class_name = hit["class"]
            f.confidence = float(hit.get("confidence", 0.9))
            f.class_source = source
            f.note = "class from model sidecar"
    return findings


def resolve_classifier(spec: Optional[str]):
    if not spec:
        return HeuristicClassifier()
    return classifier_from_spec(spec)
