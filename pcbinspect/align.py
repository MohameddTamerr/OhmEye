"""Align the golden board onto the board under test.

Several transforms are proposed, then scored: the one that actually lays the
golden board over the test board wins. A transform can be geometrically
plausible and still be half a pixel out, which lights up every silkscreen edge
as a false defect, so the score decides instead of the first success.

Proposals, in order:
  1. ORB keypoints restricted to the board fiducials (default).
  2. ORB keypoints over the whole frame.
  3. ECC euclidean, only if the feature proposals are poor or missing.
  4. Identity, flagged as not aligned.
"""

from __future__ import annotations

import cv2
import numpy as np

from .types import Alignment


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def detect_fiducials(
    img: np.ndarray,
    max_count: int = 8,
    max_radius_frac: float = 0.016,
) -> list:
    """Find small bright circular targets. Returns [(x, y, r), ...].

    The radius is capped relative to the frame because a fiducial is a small
    mark: without the cap, round solder joints come back as fiducials and the
    alignment keypoints end up in the wrong places.
    """
    g = _gray(img)
    g = cv2.medianBlur(g, 5)
    h, w = g.shape
    min_radius = 3
    max_radius = max(6, int(round(min(h, w) * max_radius_frac)))
    found: list = []

    circles = cv2.HoughCircles(
        g,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(16, int(min(h, w) * 0.06)),
        param1=110,
        param2=24,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is not None:
        for x, y, r in np.round(circles[0]).astype(int):
            found.append((float(x), float(y), float(r)))

    if len(found) < 3:
        _, bright = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            perim = cv2.arcLength(c, True)
            if perim <= 0:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if not (min_radius <= r <= max_radius):
                continue
            circularity = 4 * np.pi * area / (perim * perim)
            if circularity < 0.55 or area < 0.5 * np.pi * r * r:
                continue
            found.append((float(cx), float(cy), float(r)))

    found.sort(key=lambda t: -t[2])
    keep: list = []
    for x, y, r in found:
        if all((x - kx) ** 2 + (y - ky) ** 2 > (1.6 * max(r, kr)) ** 2 for kx, ky, kr in keep):
            keep.append((x, y, r))
    keep = keep[:max_count]
    keep.sort(key=lambda t: (round(t[1] / 40), t[0]))
    return keep


def _fiducial_mask(shape, fiducials, radius_scale: float = 7.0, floor: int = 26) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    for x, y, r in fiducials:
        cv2.circle(mask, (int(round(x)), int(round(y))), int(max(floor, r * radius_scale)), 255, -1)
    return mask


def _orb_homography(golden_gray, test_gray, mask_g, mask_t, ratio: float, ransac_px: float):
    orb = cv2.ORB_create(nfeatures=4000, fastThreshold=8)
    kp_g, des_g = orb.detectAndCompute(golden_gray, mask_g)
    kp_t, des_t = orb.detectAndCompute(test_gray, mask_t)
    if des_g is None or des_t is None or len(kp_g) < 4 or len(kp_t) < 4:
        return None, 0, 0, 0.0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = bf.knnMatch(des_g, des_t, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
    if len(good) < 6:
        return None, len(good), 0, 0.0

    src = np.float32([kp_g[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_t[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px, maxIters=5000, confidence=0.999)
    if H is None or inliers is None:
        return None, len(good), 0, 0.0

    mask = inliers.ravel().astype(bool)
    n_in = int(mask.sum())
    if n_in < 6:
        return None, len(good), n_in, 0.0
    proj = cv2.perspectiveTransform(src[mask], H)
    rms = float(np.sqrt(np.mean(np.sum((proj - dst[mask]) ** 2, axis=2))))
    return H, len(good), n_in, rms


def _ecc_affine(golden_gray, test_gray):
    """ECC euclidean alignment; returns a 3x3 golden->test matrix or None."""
    scale = 1000.0 / max(test_gray.shape)
    if scale < 1.0:
        tpl = cv2.resize(test_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        inp = cv2.resize(golden_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        tpl, inp = test_gray, golden_gray
    if tpl.shape != inp.shape:
        inp = cv2.resize(inp, (tpl.shape[1], tpl.shape[0]))

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(tpl, inp, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 5)
    except cv2.error:
        return None, 0.0
    s = 1.0 / scale
    H = np.eye(3, dtype=np.float64)
    H[:2, :2] = warp[:, :2]
    H[:2, 2] = warp[:, 2] * s
    return H, float(cc)


def _plausible(H: np.ndarray) -> bool:
    if H is None or not np.all(np.isfinite(H)):
        return False
    lin = H[:2, :2]
    scale = float(np.sqrt(abs(np.linalg.det(lin))))
    return 0.5 <= scale <= 2.0


def overlay_residual(golden_gray: np.ndarray, test_gray: np.ndarray, H: np.ndarray) -> float:
    """Mean absolute difference after laying the golden over the test board.

    Lower is better; 0 means the two boards sit exactly on each other. This is
    the number that decides which candidate transform is kept, and it is shown
    in the app as the honest measure of alignment quality.
    """
    from .diff import normalize_illumination

    h, w = test_gray.shape
    warped = cv2.warpPerspective(
        golden_gray, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    warped = cv2.GaussianBlur(warped, (3, 3), 0)
    tg = cv2.GaussianBlur(test_gray, (3, 3), 0)
    norm = normalize_illumination(warped, tg)
    m = int(0.05 * min(h, w))
    d = cv2.absdiff(norm, tg)[m:h - m, m:w - m]
    return float(d.mean())


def align(
    golden: np.ndarray,
    test: np.ndarray,
    mode: str = "fiducial_orb",
    ratio: float = 0.78,
    ransac_px: float = 3.0,
    refine: bool = False,
) -> Alignment:
    """Estimate the transform that maps golden image coords into test image coords."""
    gg, tg = _gray(golden), _gray(test)
    fid_g = detect_fiducials(golden) if mode in ("fiducial_orb", "auto") else []
    fid_t = detect_fiducials(test) if mode in ("fiducial_orb", "auto") else []
    n_fid = min(len(fid_g), len(fid_t))

    candidates: list = []

    if mode in ("fiducial_orb", "auto") and n_fid >= 3:
        H, n_good, n_in, rms = _orb_homography(
            gg, tg,
            _fiducial_mask(gg.shape, fid_g),
            _fiducial_mask(tg.shape, fid_t),
            ratio, ransac_px,
        )
        if H is not None and _plausible(H):
            candidates.append(
                Alignment(
                    method="ORB on fiducials",
                    ok=True,
                    matches=n_good,
                    inliers=n_in,
                    rms_px=rms,
                    fiducials=n_fid,
                    matrix=H,
                    note=f"{len(fid_g)} fiducials on golden, {len(fid_t)} on test",
                )
            )

    if mode in ("full_orb", "auto", "fiducial_orb"):
        H, n_good, n_in, rms = _orb_homography(gg, tg, None, None, ratio, ransac_px)
        if H is not None and _plausible(H):
            candidates.append(
                Alignment(
                    method="ORB full frame",
                    ok=True,
                    matches=n_good,
                    inliers=n_in,
                    rms_px=rms,
                    fiducials=n_fid,
                    matrix=H,
                    note="fiducial pass was not usable" if mode != "full_orb" else "",
                )
            )

    for cand in candidates:
        cand.residual = overlay_residual(gg, tg, cand.matrix)

    best = min(candidates, key=lambda c: c.residual) if candidates else None

    # Feature alignment is the accurate path; ECC is the safety net when the
    # board is too plain to match, so only run it when the result is poor.
    if best is None or best.residual > 26.0:
        H, cc = _ecc_affine(gg, tg)
        if H is not None and _plausible(H):
            ecc = Alignment(
                method="ECC euclidean",
                ok=True,
                fiducials=n_fid,
                matrix=H,
                note=f"correlation {cc:.3f}, no usable feature matches",
            )
            ecc.residual = overlay_residual(gg, tg, H)
            if best is None or ecc.residual < best.residual:
                best = ecc

    if best is None:
        return Alignment(
            method="none",
            ok=False,
            fiducials=n_fid,
            matrix=np.eye(3),
            note="alignment failed; the diff is unaligned and will be noisy",
        )

    if refine:
        best.matrix, cc = _refine_ecc(gg, tg, best.matrix)
        best.residual = overlay_residual(gg, tg, best.matrix)
        best.note = (best.note + f", ECC polish cc {cc:.4f}").strip(", ")

    best.note = f"{best.note}, overlay residual {best.residual:.1f}".strip(", ")
    return best


def _refine_ecc(golden_gray, test_gray, H):
    """Polish a homography with ECC on the whole frame."""
    h, w = test_gray.shape
    warped = cv2.warpPerspective(
        golden_gray, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-6)
    try:
        cc, warp = cv2.findTransformECC(test_gray, warped, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 5)
    except cv2.error:
        return H, 0.0
    W = np.eye(3, dtype=np.float64)
    W[:2, :] = warp
    return W @ H, float(cc)


def warp_golden(golden: np.ndarray, al: Alignment, size) -> np.ndarray:
    """Warp the golden board into the test board's pixel grid."""
    w, h = size
    H = al.matrix if al.matrix is not None else np.eye(3)
    return cv2.warpPerspective(
        golden, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
