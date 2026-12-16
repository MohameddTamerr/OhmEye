"""Select a matching board from the catalog using image content."""

from __future__ import annotations

import cv2
import numpy as np

from .align import _gray, _plausible, overlay_residual


def _catalog_gray(image: np.ndarray) -> np.ndarray:
    gray = _gray(image)
    height, width = gray.shape
    scale = min(1.0, 960 / max(height, width))
    if scale == 1.0:
        return gray
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _distributed(points: np.ndarray, shape: tuple[int, int]) -> bool:
    height, width = shape
    fractional = points / [width, height]
    cells = np.floor(fractional * 4).astype(int)
    return bool(np.all(np.ptp(fractional, axis=0) >= 0.45) and len(np.unique(cells, axis=0)) >= 7)


def _reference_score(
    reference: np.ndarray, target: np.ndarray, keypoints: tuple, descriptors: np.ndarray,
    detector: cv2.ORB, matcher: cv2.BFMatcher,
) -> float | None:
    ref_keypoints, ref_descriptors = detector.detectAndCompute(reference, None)
    if ref_descriptors is None:
        return None

    pairs = matcher.knnMatch(ref_descriptors, descriptors, k=2)
    good = [first for first, second in (pair for pair in pairs if len(pair) == 2)
            if first.distance < 0.75 * second.distance]
    if len(good) < 35:
        return None

    source = np.float32([ref_keypoints[match.queryIdx].pt for match in good])
    dest = np.float32([keypoints[match.trainIdx].pt for match in good])
    transform, inliers = cv2.findHomography(source, dest, cv2.RANSAC, 3.0)
    if not _plausible(transform) or inliers is None:
        return None

    accepted = inliers.ravel().astype(bool)
    if accepted.sum() < 35 or accepted.mean() < 0.50:
        return None
    if not (_distributed(source[accepted], reference.shape) and _distributed(dest[accepted], target.shape)):
        return None

    # Feature matches can describe a small repeated subassembly. Require most
    # of the target image to be covered and compare the aligned boards as a whole.
    covered = cv2.warpPerspective(
        np.ones(reference.shape, dtype=np.uint8), transform, target.shape[::-1], flags=cv2.INTER_NEAREST
    )
    if covered.mean() < 0.75:
        return None
    return overlay_residual(reference, target, transform)


def find_reference(test: np.ndarray, references: dict[str, np.ndarray]) -> str | None:
    """Return the best supported catalog key, or None for weak or ambiguous matches."""
    target = _catalog_gray(test)
    detector = cv2.ORB_create(nfeatures=3000, fastThreshold=8)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    keypoints, descriptors = detector.detectAndCompute(target, None)
    if descriptors is None or len(keypoints) < 35:
        return None

    scores = []
    for name, image in references.items():
        score = _reference_score(_catalog_gray(image), target, keypoints, descriptors, detector, matcher)
        if score is not None and np.isfinite(score):
            scores.append((score, name))

    if not scores:
        return None
    scores.sort()
    best, name = scores[0]
    if best > 18.0 or (len(scores) > 1 and scores[1][0] - best < max(2.0, best * 0.35)):
        return None
    return name
