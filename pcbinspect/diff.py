"""Difference the aligned pair, threshold it, and turn it into defect regions.

Two stages, because a single defect often breaks into several bright fragments:

  find_blobs   - connected components on the thresholded diff
  merge_blobs  - fragments whose boxes are within `merge_gap` px become one
                 finding, which keeps the report at "one defect, one finding"

The merged finding keeps its fragments, so the classifier can still see that a
missing part also has a raised lump at one end (a tombstone) or a displaced
polarity dot.
"""

from __future__ import annotations

import cv2
import numpy as np


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def normalize_illumination(golden_gray: np.ndarray, test_gray: np.ndarray) -> np.ndarray:
    """Fit test = a*golden + b on the bright board pixels and rescale the golden."""
    g = golden_gray.astype(np.float32).ravel()
    t = test_gray.astype(np.float32).ravel()
    if g.size == 0:
        return golden_gray
    sel = (g > np.percentile(g, 40)) & (t > np.percentile(t, 40))
    if sel.sum() < 100:
        sel = np.ones_like(g, dtype=bool)
    A = np.stack([g[sel], np.ones(int(sel.sum()), np.float32)], axis=1)
    try:
        coef, *_ = np.linalg.lstsq(A, t[sel], rcond=None)
    except np.linalg.LinAlgError:
        return golden_gray
    a = float(np.clip(coef[0], 0.6, 1.6))
    b = float(np.clip(coef[1], -70.0, 70.0))
    out = np.clip(golden_gray.astype(np.float32) * a + b, 0, 255)
    return out.astype(np.uint8)


def local_normalize(gray: np.ndarray, sigma: float = 41.0) -> np.ndarray:
    """Divide out slow lighting changes (vignetting, lamp angle).

    Each pixel is compared with its own neighbourhood average, so a board lit
    from the left and the same board lit from the right land on the same scale.
    Edges keep their contrast; broad gradients disappear.
    """
    f = gray.astype(np.float32)
    bg = cv2.GaussianBlur(f, (0, 0), sigma)
    bg = np.maximum(bg, 1.0)
    out = f / bg * float(bg.mean())
    return np.clip(out, 0, 255).astype(np.uint8)


def tolerance_diff(gray_a: np.ndarray, gray_b: np.ndarray, radius: int = 1) -> np.ndarray:
    """Smallest difference found when gray_a may slide by up to `radius` px."""
    if radius <= 0:
        return cv2.absdiff(gray_a, gray_b)
    best = cv2.absdiff(gray_a, gray_b)
    h, w = gray_a.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(
                gray_a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            best = np.minimum(best, cv2.absdiff(shifted, gray_b))
    return best


def _blur(img: np.ndarray, k: int) -> np.ndarray:
    if k and k >= 3:
        k = k if k % 2 == 1 else k + 1
        return cv2.GaussianBlur(img, (k, k), 0)
    return img


def diff_maps(
    warped_golden: np.ndarray,
    test: np.ndarray,
    blur_ksize: int = 5,
    normalize: bool = True,
    local_norm: bool = True,
    tolerance_px: int = 0,
) -> tuple:
    """Return (absolute diff, signed diff as test - golden).

    The difference is taken per colour channel in Lab and the largest channel
    difference wins. Greyscale alone is not enough: a black part on green
    soldermask is almost the same brightness as the mask it sits on, so a
    missing part barely shows in grey while it is obvious in colour.
    """
    g = _blur(warped_golden, blur_ksize)
    t = _blur(test, blur_ksize)
    if g.ndim == 2:
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)

    lab_g = cv2.cvtColor(g, cv2.COLOR_BGR2LAB).astype(np.int16)
    lab_t = cv2.cvtColor(t, cv2.COLOR_BGR2LAB).astype(np.int16)

    if local_norm:
        lg = np.stack(
            [local_normalize(lab_g[:, :, c].astype(np.uint8)) for c in range(3)], -1
        ).astype(np.int16)
        lt = np.stack(
            [local_normalize(lab_t[:, :, c].astype(np.uint8)) for c in range(3)], -1
        ).astype(np.int16)
        d = np.abs(lt - lg)
    elif normalize:
        Lg = normalize_illumination(
            lab_g[:, :, 0].astype(np.uint8), lab_t[:, :, 0].astype(np.uint8)
        )
        lg = lab_g.copy()
        lg[:, :, 0] = Lg.astype(np.int16)
        d = np.abs(lab_t - lg)
    else:
        d = np.abs(lab_t - lab_g)

    absd = np.clip(d.max(axis=2), 0, 255).astype(np.uint8)
    if tolerance_px > 0:
        absd = tolerance_diff(absd, np.zeros_like(absd), 0)

    signed = _gray(t).astype(np.int16) - _gray(g).astype(np.int16)
    return absd, signed


def _bbox_gap(a, b) -> int:
    dx = max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3]))
    return max(dx, dy)


def _features_from_mask(sub: np.ndarray, vals: np.ndarray, sgn: np.ndarray, bbox) -> dict:
    ys, xs = np.nonzero(sub)
    x, y, bw, bh = bbox
    px = xs.astype(np.float32) - xs.mean()
    py = ys.astype(np.float32) - ys.mean()
    cov = np.array(
        [[float((px * px).mean()), float((px * py).mean())],
         [float((px * py).mean()), float((py * py).mean())]],
        dtype=np.float32,
    )
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    major = 2.0 * float(np.sqrt(max(ev[0], 1e-6)))
    minor = 2.0 * float(np.sqrt(max(ev[1], 1e-6)))
    mean_signed = float(sgn.mean())
    if mean_signed > 8:
        polarity = "added"
    elif mean_signed < -8:
        polarity = "missing"
    else:
        polarity = "mixed"
    area = int(sub.sum())
    return {
        "x": int(x),
        "y": int(y),
        "w": int(bw),
        "h": int(bh),
        "cx": float(x + bw / 2.0),
        "cy": float(y + bh / 2.0),
        "area_px": area,
        "peak_diff": float(vals.max()),
        "mean_diff": float(vals.mean()),
        "polarity": polarity,
        "mean_signed": round(mean_signed, 1),
        "elongation": round(float(major / max(minor, 0.6)), 3),
        "extent": round(float(area) / float(max(bw * bh, 1)), 3),
        "major_px": round(major, 2),
        "minor_px": round(minor, 2),
    }


def find_blobs(
    absdiff: np.ndarray,
    signed: np.ndarray,
    threshold: float,
    min_area: int,
    open_ksize: int = 3,
    max_area_frac: float = 0.35,
    merge_gap: int = 7,
) -> list:
    """Threshold the diff and return one feature dict per defect region."""
    mask = np.zeros(absdiff.shape, np.uint8)
    mask[absdiff >= threshold] = 255
    if open_ksize >= 3:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_ksize, open_ksize), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = absdiff.shape
    limit = max_area_frac * h * w

    fine = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < max(4, min_area // 4) or area > limit:
            continue
        fine.append({"label": i, "bbox": (x, y, bw, bh), "area": area})

    # Union-find over fragments that sit close together.
    parent = list(range(len(fine)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(fine)):
        for j in range(i + 1, len(fine)):
            if _bbox_gap(fine[i]["bbox"], fine[j]["bbox"]) <= merge_gap:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict = {}
    for i, f in enumerate(fine):
        groups.setdefault(find(i), []).append(f)

    out = []
    for members in groups.values():
        x0 = min(m["bbox"][0] for m in members)
        y0 = min(m["bbox"][1] for m in members)
        x1 = max(m["bbox"][0] + m["bbox"][2] for m in members)
        y1 = max(m["bbox"][1] + m["bbox"][3] for m in members)
        ids = [m["label"] for m in members]
        sub = np.isin(labels[y0:y1, x0:x1], ids)
        area = int(sub.sum())
        if area < min_area:
            continue
        vals = absdiff[y0:y1, x0:x1][sub].astype(np.float32)
        sgn = signed[y0:y1, x0:x1][sub].astype(np.float32)
        feat = _features_from_mask(sub, vals, sgn, (x0, y0, x1 - x0, y1 - y0))

        parts = []
        for m in members:
            px, py, pw, ph = m["bbox"]
            psub = np.isin(labels[py:py + ph, px:px + pw], [m["label"]])
            if not psub.any():
                continue
            parts.append(
                _features_from_mask(
                    psub,
                    absdiff[py:py + ph, px:px + pw][psub].astype(np.float32),
                    signed[py:py + ph, px:px + pw][psub].astype(np.float32),
                    (px, py, pw, ph),
                )
            )
        feat["parts"] = parts
        feat["n_parts"] = len(parts)
        out.append(feat)

    out.sort(key=lambda d: (d["y"], d["x"]))
    return out
