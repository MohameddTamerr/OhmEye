"""His Colab pipeline, ported as-is.

Source: /downloads/ohmeye_reference_code.py (notebook cells 92, 95, 97, 100,
129, 141, 148), lifted verbatim from his notebook. Function bodies are his;
only the notebook scaffolding (cells that loaded the CSV, the plotting, the
`df`/`eval_rows` loops) is dropped.

One thing is NOT his, because it was not in the code he sent:
`preprocess_pcb`. `register_to_template` calls `preprocess_pcb(template)[2]`
and that cell lives earlier in his notebook. See `_preprocess_pcb` below.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

MIN_THRESHOLD = 25   # Otsu alone goes too low on an almost-black difference image
MIN_AREA = 30        # smaller blobs are treated as noise

PATCH_SIZE = 64

BEST = dict(min_thr=10, use_otsu=False, k_open=3, k_close=9)


# --- the one function that was not in the code he sent -----------------------

def _preprocess_pcb(img):
    """Stand-in for his `preprocess_pcb`.

    Only element [2] is used by `register_to_template`, and only as the image
    ORB detects keypoints on. His notebook does some enhancement there (denoise
    / CLAHE style); that cell was not in the code he sent. This returns the
    greyscale copy in slot 2 so the ORB step gets the same kind of input.
    It does not touch anything downstream: the homography is applied to the
    original BGR test image, and the features are computed from greyscale
    crops of the original template and aligned test.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return img, img, g


preprocess_pcb = _preprocess_pcb


# --- cell 92 -----------------------------------------------------------------

def register_to_template(template, test):
    """Step 5: align the test PCB to its template with ORB + RANSAC."""
    tpl = preprocess_pcb(template)[2]
    tst = preprocess_pcb(test)[2]

    orb = cv2.ORB_create(nfeatures=5000)
    kp1, des1 = orb.detectAndCompute(tpl, None)
    kp2, des2 = orb.detectAndCompute(tst, None)
    if des1 is None or des2 is None:
        raise ValueError("ORB found no descriptors")

    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des2, des1, k=2)
    good = [p[0] for p in pairs
            if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 10:
        raise ValueError("Not enough good matches")

    src = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        raise ValueError("Homography estimation failed")

    size = (template.shape[1], template.shape[0])
    aligned = cv2.warpPerspective(test, H, size)
    valid = cv2.warpPerspective(
        np.full(test.shape[:2], 255, np.uint8), H, size, flags=cv2.INTER_NEAREST
    )
    # shrink the valid area a little to drop warping artefacts at the borders
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return aligned, valid


def segment_defects(template, aligned, valid):
    """Steps 6-8: subtraction, thresholding, morphology."""
    ref = cv2.GaussianBlur(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    tst = cv2.GaussianBlur(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    diff = cv2.absdiff(ref, tst)
    diff[valid == 0] = 0

    otsu, _ = cv2.threshold(diff[valid > 0], 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(otsu, MIN_THRESHOLD)
    _, binary = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)    # remove noise
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close)  # join fragments
    return diff, binary, closed, thr


# --- cell 95 -----------------------------------------------------------------

def localize_defects(mask):
    """Return one bounding box (x, y, w, h, area) per connected component."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [tuple(int(v) for v in stats[i]) for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]


def iou(a, b):
    """Boxes given as (xmin, ymin, xmax, ymax)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(boxes, gt, min_iou=0.2):
    """One-to-one greedy matching. Returns {detection index: ground-truth row}."""
    gt_rows = list(gt.itertuples(index=False))
    scores = []
    for i, (x, y, w, h, _) in enumerate(boxes):
        for j, g in enumerate(gt_rows):
            s = iou((x, y, x+w, y+h), (g.xmin, g.ymin, g.xmax, g.ymax))
            cx, cy = x + w / 2, y + h / 2
            center_inside = g.xmin <= cx <= g.xmax and g.ymin <= cy <= g.ymax
            if center_inside or s >= min_iou:
                scores.append((s, i, j))
    matches, used = {}, set()
    for s, i, j in sorted(scores, reverse=True):
        if i not in matches and j not in used:
            matches[i] = gt_rows[j]
            used.add(j)
    return matches


# --- cell 97 -----------------------------------------------------------------

def crop_square(img, box, pad_value=0, scale=1.6, min_side=64):
    x, y, w, h = box[:4]
    side = int(max(min_side, scale * max(w, h)))
    x1, y1 = x + w // 2 - side // 2, y + h // 2 - side // 2
    pad = side
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=pad_value)
    crop = padded[y1+pad:y1+pad+side, x1+pad:x1+pad+side]
    return cv2.resize(crop, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)


# --- cell 100 ----------------------------------------------------------------

def extract_features(test, ref, mask, width, height):
    signed = test.astype(np.float32) - ref.astype(np.float32)
    m = (mask > 127).astype(np.uint8)
    if m.sum() == 0:
        m[PATCH_SIZE // 2, PATCH_SIZE // 2] = 1
    inside = m > 0
    ring = (cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0) & ~inside
    if not ring.any():
        ring = ~inside

    hog_args = dict(orientations=9, pixels_per_cell=(16, 16),
                    cells_per_block=(2, 2), block_norm="L2-Hys")
    hog_test = hog(test, **hog_args)
    hog_diff = hog(cv2.absdiff(test, ref), **hog_args)

    lbp = local_binary_pattern(test, P=8, R=1, method="uniform")
    lbp_hist = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    hull = cv2.contourArea(cv2.convexHull(c))
    shape = [
        np.log1p(width), np.log1p(height), width / max(height, 1),
        m.mean(),
        area / max(hull, 1),                        # solidity
        4 * np.pi * area / max(perimeter**2, 1),    # circularity
        len(contours),
    ]

    change = [
        signed[inside].mean() / 255,
        (signed[inside] > 25).mean(),     # got brighter
        (signed[inside] < -25).mean(),    # got darker
        ref[inside].mean() / 255,  test[inside].mean() / 255,
        ref[ring].mean() / 255,    test[ring].mean() / 255,
        ref[ring].std() / 255,     test[ring].std() / 255,
    ]
    return np.concatenate([hog_test, hog_diff, lbp_hist, shape, change]).astype(np.float32)


# --- cell 129 ----------------------------------------------------------------

def inspect_board(template, test, model, scaler=None):
    aligned, valid = register_to_template(template, test)
    _, _, mask, _ = segment_defects(template, aligned, valid)
    boxes = localize_defects(mask)

    tpl_g = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    tst_g = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

    dets = []
    for b in boxes:
        x, y, w, h, _ = b
        f = extract_features(crop_square(tst_g, b), crop_square(tpl_g, b),
                             crop_square(mask, b), w, h).reshape(1, -1)
        if scaler is not None:
            f = scaler.transform(f)
        dets.append({"box": (x, y, x + w, y + h),
                     "label": model.predict(f)[0],
                     "conf": float(model.predict_proba(f).max())})
    return aligned, dets


# --- cell 141 ----------------------------------------------------------------

def make_mask(diff, otsu, min_thr=25, use_otsu=True, k_open=3, k_close=9):
    thr = max(otsu, min_thr) if use_otsu else min_thr
    _, m = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    if k_open > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    if k_close > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    return m


def inspect_board_p(template, test, model, scaler=None, **params):
    aligned, valid = register_to_template(template, test)
    diff, _, _, _ = segment_defects(template, aligned, valid)
    otsu = cv2.threshold(diff[valid > 0], 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    mask = make_mask(diff, otsu, **params)
    boxes = localize_defects(mask)          # min area 30, same as before

    tpl_g = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    tst_g = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    dets = []
    for b in boxes:
        x, y, w, h, _ = b
        f = extract_features(crop_square(tst_g, b), crop_square(tpl_g, b),
                             crop_square(mask, b), w, h).reshape(1, -1)
        if scaler is not None:
            f = scaler.transform(f)
        dets.append({"box": (x, y, x + w, y + h),
                     "label": model.predict(f)[0],
                     "conf": float(model.predict_proba(f).max())})
    return aligned, dets


# --- cell 148 ----------------------------------------------------------------

def inspect_aligned(template, aligned, valid, model, scaler=None, drop_bg=True):
    diff, _, _, _ = segment_defects(template, aligned, valid)
    otsu = cv2.threshold(diff[valid > 0], 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    mask = make_mask(diff, otsu, **BEST)
    tpl_g = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    tst_g = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    dets = []
    for b in localize_defects(mask):
        x, y, w, h, _ = b
        f = extract_features(crop_square(tst_g, b), crop_square(tpl_g, b),
                             crop_square(mask, b), w, h).reshape(1, -1)
        if scaler is not None:
            f = scaler.transform(f)
        label = model.predict(f)[0]
        if drop_bg and label == "background":
            continue
        dets.append({"box": (x, y, x + w, y + h), "label": label})
    return dets


inspect_best = lambda tpl, img, model, sc: inspect_board_p(tpl, img, model, sc, **BEST)
