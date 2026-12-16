"""Data types shared across the inspection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Severity per class. "critical" findings drive a FAIL verdict on their own.
SEVERITY = {
    "solder bridge": "critical",
    "missing component": "critical",
    "tombstone": "critical",
    "wrong polarity": "critical",
    "scratch": "major",
    "insufficient solder": "major",
    "excess solder": "review",
    "unclassified change": "review",
    # his model's classes (DeepPCB vocabulary). A short is a solder bridge and an
    # open circuit or a missing hole is a broken board, so those are critical;
    # the copper-shape defects are major.
    "short": "critical",
    "open_circuit": "critical",
    "missing_hole": "critical",
    "mouse_bite": "major",
    "spur": "major",
    "spurious_copper": "major",
}


@dataclass
class Alignment:
    """How the golden board was mapped onto the test board."""

    method: str
    ok: bool
    matches: int = 0
    inliers: int = 0
    rms_px: float = 0.0
    fiducials: int = 0
    residual: float = 0.0
    matrix: Optional[np.ndarray] = None  # golden -> test, 3x3
    note: str = ""

    def to_dict(self) -> dict:
        d = {
            "method": self.method,
            "ok": self.ok,
            "matches": self.matches,
            "inliers": self.inliers,
            "rms_px": round(self.rms_px, 3),
            "fiducials": self.fiducials,
            "overlay_residual": round(self.residual, 2),
            "note": self.note,
        }
        return d


@dataclass
class Finding:
    """One detected defect, in test-image pixel coordinates."""

    index: int
    x: int
    y: int
    w: int
    h: int
    cx: float
    cy: float
    area_px: int
    peak_diff: float
    mean_diff: float
    polarity: str  # added | missing | mixed
    elongation: float
    extent: float
    class_name: str = "unclassified change"
    confidence: float = 0.0
    class_source: str = "heuristic"
    note: str = ""
    merge_with: object = None  # partner finding when two fragments are one defect

    @property
    def bbox(self) -> tuple:
        return (self.x, self.y, self.w, self.h)

    @property
    def severity(self) -> str:
        return SEVERITY.get(self.class_name, "review")

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "id": f"F{self.index:02d}",
            "bbox": [self.x, self.y, self.w, self.h],
            "center": [round(self.cx, 2), round(self.cy, 2)],
            "area_px": self.area_px,
            "peak_diff": round(self.peak_diff, 1),
            "mean_diff": round(self.mean_diff, 1),
            "polarity": self.polarity,
            "elongation": round(self.elongation, 2),
            "class": self.class_name,
            "severity": self.severity,
            "confidence": round(self.confidence, 3),
            "class_source": self.class_source,
            "note": self.note,
        }


@dataclass
class Inspection:
    findings: list = field(default_factory=list)
    alignment: Alignment = field(default_factory=lambda: Alignment("none", False))
    threshold: float = 0.0
    min_area: int = 0
    verdict: str = "NO RESULT"
    impression: str = ""
    diff: Optional[np.ndarray] = None
    warped_golden: Optional[np.ndarray] = None
    elapsed_ms: float = 0.0
    # set when his model drove the run: the image the boxes are in (his aligned
    # test board, in the template frame), the candidates his model called
    # background, and what the pickle says about itself.
    board: Optional[np.ndarray] = None
    dropped_background: int = 0
    candidates: int = 0
    model_info: dict = field(default_factory=dict)
    model_note: str = ""

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "critical")

    def counts(self) -> dict:
        out: dict = {}
        for f in self.findings:
            out[f.class_name] = out.get(f.class_name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))
