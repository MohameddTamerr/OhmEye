"""Score a run against ground truth: precision and recall, overall and per class.

Two different questions, kept apart on purpose:

* detection - did the run find the defect that was injected? (geometry only)
* classification - did it name it correctly? (label on the matched pair)

Matching rule: IoU at or above the threshold, or the two boxes contain each
other's centres. The second clause is there for thin defects such as scratches,
where a correct detection still has a low IoU against a slightly wider truth box.
"""

from __future__ import annotations

import json
from typing import Optional


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(union, 1))


def _center(b):
    return (b[0] + b[2] / 2.0, b[1] + b[3] / 2.0)


def _inside(pt, box) -> bool:
    return box[0] <= pt[0] <= box[0] + box[2] and box[1] <= pt[1] <= box[1] + box[3]


def _overlaps(a, b, iou_thr: float) -> bool:
    if _iou(a, b) >= iou_thr:
        return True
    # A prediction whose centre falls inside the truth region, or a truth region
    # whose centre falls inside the prediction, is that same defect. The truth
    # boxes cover the whole damaged area (a missing part is one box), while a
    # prediction may be only the fragment that differed most.
    return _inside(_center(a), b) or _inside(_center(b), a)


def match(preds: list, truths: list, iou_thr: float = 0.25) -> dict:
    """Greedy best-first matching of predicted boxes to truth boxes."""
    pairs = []
    for pi, p in enumerate(preds):
        for ti, t in enumerate(truths):
            score = _iou(p, t)
            if _overlaps(p, t, iou_thr):
                pairs.append((score, pi, ti))
    pairs.sort(key=lambda x: -x[0])

    used_p, used_t, matched = set(), set(), []
    for score, pi, ti in pairs:
        if pi in used_p or ti in used_t:
            continue
        used_p.add(pi)
        used_t.add(ti)
        matched.append((pi, ti, score))

    return {
        "matched": matched,
        "fp": [i for i in range(len(preds)) if i not in used_p],
        "fn": [i for i in range(len(truths)) if i not in used_t],
    }


def evaluate(
    findings: list,
    truths: list,
    iou_thr: float = 0.25,
    mm_per_px: Optional[float] = None,
) -> dict:
    """findings: Finding objects. truths: dicts with class and bbox."""
    pred_boxes = [f.bbox for f in findings]
    pred_classes = [f.class_name for f in findings]
    truth_boxes = [tuple(t["bbox"]) for t in truths]
    truth_classes = [t["class"] for t in truths]

    m = match(pred_boxes, truth_boxes, iou_thr)
    matched = m["matched"]
    tp = len(matched)

    # One injected defect can show up as more than one blob (a moved polarity
    # mark is one removed dot plus one added dot). A prediction whose centre
    # lands inside a truth box that already matched is that same defect, so it
    # is absorbed rather than counted as a false positive. Reported separately.
    matched_truth = {ti for _, ti, _ in matched}
    absorbed, real_fp = [], []
    for pi in m["fp"]:
        c = _center(pred_boxes[pi])
        if any(_inside(c, truth_boxes[ti]) for ti in matched_truth):
            absorbed.append(pi)
        else:
            real_fp.append(pi)
    fp = len(real_fp)
    fn = len(m["fn"])

    correct = [(pi, ti) for pi, ti, _ in matched if pred_classes[pi] == truth_classes[ti]]
    class_hits = len(correct)

    # Position error for matched pairs, in px and mm.
    errs = []
    for pi, ti, _ in matched:
        px, py = _center(pred_boxes[pi])
        tx, ty = _center(truth_boxes[ti])
        errs.append(((px - tx) ** 2 + (py - ty) ** 2) ** 0.5)

    per_class = {}
    classes = sorted(set(truth_classes) | set(pred_classes))
    for c in classes:
        c_tp = sum(1 for pi, ti in correct if truth_classes[ti] == c)
        c_pred = sum(1 for p in pred_classes if p == c)
        c_true = sum(1 for t in truth_classes if t == c)
        # Unmatched predictions of this class are false positives for the class.
        c_matched_pred = sum(1 for pi, _, _ in matched if pred_classes[pi] == c)
        c_fp = c_pred - c_matched_pred + (sum(1 for pi, ti, _ in matched
                                              if pred_classes[pi] == c and truth_classes[ti] != c))
        c_fn = c_true - c_tp
        per_class[c] = {
            "truth": c_true,
            "predicted": c_pred,
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision": round(c_tp / (c_tp + c_fp), 3) if (c_tp + c_fp) else None,
            "recall": round(c_tp / (c_tp + c_fn), 3) if (c_tp + c_fn) else None,
        }

    def ratio(a, b):
        return round(a / b, 3) if b else None

    out = {
        "iou_threshold": iou_thr,
        "detection": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "absorbed_multi_blob": len(absorbed),
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        },
        "classification": {
            "correct": class_hits,
            "of_matched": tp,
            "accuracy": ratio(class_hits, tp),
        },
        "per_class": per_class,
        "position_error_px": {
            "mean": round(sum(errs) / len(errs), 2) if errs else None,
            "max": round(max(errs), 2) if errs else None,
        },
        "unmatched_predictions": [
            {"id": f"F{findings[i].index:02d}", "class": pred_classes[i], "bbox": list(pred_boxes[i])}
            for i in real_fp
        ],
        "missed_truth": [
            {"id": truths[i].get("id", str(i)), "class": truth_classes[i], "bbox": list(truth_boxes[i])}
            for i in m["fn"]
        ],
    }
    if mm_per_px and errs:
        out["position_error_mm"] = {
            "mean": round(sum(errs) / len(errs) * mm_per_px, 3),
            "max": round(max(errs) * mm_per_px, 3),
        }
    return out


def load_ground_truth(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
