"""PCB defect inspection: align a test board to a golden board, diff, find defects."""

from .types import Alignment, Finding, Inspection
from .pipeline import inspect_pair, InspectionConfig

__all__ = [
    "Alignment",
    "Finding",
    "Inspection",
    "inspect_pair",
    "InspectionConfig",
]
