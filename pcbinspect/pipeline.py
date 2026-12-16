"""Run the whole inspection: align, diff, filter, classify, verdict."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .align import align, warp_golden
from .classify import (
    CLASSES,
    HeuristicClassifier,
    apply_sidecar,
    build_context,
    pair_polarity_marks,
    pair_tombstones,
    resolve_classifier,
)
from .diff import diff_maps, find_blobs
from .types import Finding, Inspection

SEVERITY_RANK = {"critical": 0, "major": 1, "review": 2}


@dataclass
class InspectionConfig:
    threshold: float = 30.0
    min_area: int = 40
    align_mode: str = "fiducial_orb"
    blur_ksize: int = 5
    normalize_light: bool = True
    local_norm: bool = True
    tolerance_px: int = 1
    open_ksize: int = 3
    classifier_spec: Optional[str] = None
    sidecar: Optional[dict] = None
    mm_per_px: Optional[float] = None
    max_findings: int = 400
    merge_gap: int = 7
    refine: bool = False
    # his trained Random Forest: when set, his whole pipeline runs instead of
    # the diff stage below (his boxes, his mask, his 674-d features, his labels).
    model_path: Optional[str] = None
    drop_background: bool = True


def _verdict(findings: list, alignment_ok: bool) -> tuple:
    if not alignment_ok:
        return (
            "UNRELIABLE",
            "The two boards could not be aligned. Everything below is a raw pixel "
            "difference, not a defect list. Re-shoot both boards or use a pair that "
            "shows the same fiducials.",
        )
    if not findings:
        return (
            "PASS",
            "No difference above the current threshold and minimum area. "
            "Nothing flagged on this board.",
        )
    crit = [f for f in findings if f.severity == "critical"]
    if crit:
        names = sorted({f.class_name for f in crit})
        return (
            "FAIL",
            f"{len(findings)} finding(s), {len(crit)} critical ({', '.join(names)}). "
            "Reject the board and rework the flagged joints.",
        )
    return (
        "REVIEW",
        f"{len(findings)} finding(s), none critical. Send for visual review before "
        "the board ships.",
    )


def _merge_paired(findings: list) -> list:
    """Fuse the two fragments that are really one defect (a moved polarity mark)."""
    out = []
    for f in findings:
        partner = f.merge_with
        if partner is not None:
            x0, y0 = min(f.x, partner.x), min(f.y, partner.y)
            x1 = max(f.x + f.w, partner.x + partner.w)
            y1 = max(f.y + f.h, partner.y + partner.h)
            f.x, f.y, f.w, f.h = x0, y0, x1 - x0, y1 - y0
            f.cx, f.cy = x0 + (x1 - x0) / 2.0, y0 + (y1 - y0) / 2.0
            f.area_px += partner.area_px
            f.peak_diff = max(f.peak_diff, partner.peak_diff)
            f.polarity = "mixed"
            f.merge_with = None
        out.append(f)
    return out


def inspect_pair(golden: np.ndarray, test: np.ndarray, config: InspectionConfig = None) -> Inspection:
    """Inspect one board against its golden reference.

    golden and test are BGR uint8 arrays. Findings come back in test-image pixels.
    """
    cfg = config or InspectionConfig()
    t0 = time.perf_counter()

    model_error = ""
    if cfg.model_path:
        from .ohmeye import run_model_inspection

        try:
            return run_model_inspection(golden, test, cfg.model_path, cfg.drop_background)
        except Exception as exc:  # a broken model must not kill the run
            model_error = (
                f"His model could not run ({type(exc).__name__}: {exc}). "
                "The built-in diff stage and rules classifier produced this report instead."
            )

    h, w = test.shape[:2]
    al = align(golden, test, mode=cfg.align_mode, refine=cfg.refine)
    warped = warp_golden(golden, al, (w, h))
    absd, signed = diff_maps(
        warped, test, cfg.blur_ksize, cfg.normalize_light, cfg.local_norm, cfg.tolerance_px
    )
    blobs = find_blobs(
        absd, signed, cfg.threshold, cfg.min_area,
        open_ksize=cfg.open_ksize, merge_gap=cfg.merge_gap,
    )[: cfg.max_findings]

    classifier = resolve_classifier(cfg.classifier_spec)
    findings = []
    for i, feat in enumerate(blobs, start=1):
        ctx = build_context(test, warped, absd, signed, feat)
        try:
            cls, conf, note = classifier.classify(ctx)
        except Exception as exc:  # a broken model must not kill the run
            cls, conf, note = "unclassified change", 0.0, f"classifier error: {exc}"
        if cls not in CLASSES:
            cls = "unclassified change"
        findings.append(
            Finding(
                index=i,
                x=feat["x"],
                y=feat["y"],
                w=feat["w"],
                h=feat["h"],
                cx=feat["cx"],
                cy=feat["cy"],
                area_px=feat["area_px"],
                peak_diff=feat["peak_diff"],
                mean_diff=feat["mean_diff"],
                polarity=feat["polarity"],
                elongation=feat["elongation"],
                extent=feat["extent"],
                class_name=cls,
                confidence=round(float(conf), 3),
                class_source=classifier.name,
                note=note,
            )
        )

    if isinstance(classifier, HeuristicClassifier):
        pair_tombstones(findings)
        findings = pair_polarity_marks(findings)
        findings = _merge_paired(findings)

    # Stable order: worst first, then reading order. Ids are assigned after the
    # sort so a sidecar written against one run still lines up with the next.
    findings.sort(key=lambda f: (SEVERITY_RANK.get(f.severity, 3), f.y, f.x))
    for i, f in enumerate(findings, start=1):
        f.index = i

    if cfg.sidecar:
        apply_sidecar(findings, cfg.sidecar)

    verdict, impression = _verdict(findings, al.ok)
    insp = Inspection(
        findings=findings,
        alignment=al,
        threshold=cfg.threshold,
        min_area=cfg.min_area,
        verdict=verdict,
        impression=impression,
        diff=absd,
        warped_golden=warped,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    insp.model_note = model_error
    return insp
