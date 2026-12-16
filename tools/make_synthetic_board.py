"""Render a synthetic PCB pair with injected defects, plus ground truth.

Two renders of the same board: a golden reference and a board under test with
deliberate defects. The test board is rotated, scaled, translated, lit
differently and noised, so alignment has real work to do. Defect boxes are
transformed with the same matrix, so the ground truth is exact.

    python tools/make_synthetic_board.py --out examples --seed 7
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

W, H = 1200, 860
MM_W = 84.0  # board is 84 x 60 mm, so the ground truth can be reported in mm

MASK = (54, 88, 30)        # soldermask, BGR
MASK_DARK = (46, 76, 26)
TRACE = (78, 128, 62)
TRACE_DIM = (64, 104, 48)
PAD = (92, 166, 198)       # gold pad
SOLDER = (196, 198, 196)   # solder fillet, near-neutral bright
BODY = (50, 46, 44)        # dark plastic body
SILK = (218, 226, 226)
COPPER = (96, 140, 200)    # exposed copper, brighter than mask
FID = (232, 232, 226)


def _rect(img, x, y, w, h, colour, thickness=-1):
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), colour, thickness)


def draw_fiducial(img, x, y, r=11):
    cv2.circle(img, (int(x), int(y)), int(r), (0, 0, 0), -1)
    cv2.circle(img, (int(x), int(y)), int(r), FID, 2)
    cv2.circle(img, (int(x), int(y)), max(2, int(r * 0.45)), SOLDER, -1)
    cv2.line(img, (int(x - r - 9), int(y)), (int(x + r + 9), int(y)), FID, 1)
    cv2.line(img, (int(x), int(y - r - 9)), (int(x), int(y + r + 9)), FID, 1)


def layout():
    """Fixed board layout: parts with body, two pads each."""
    parts = []
    rows = [130, 300, 470, 640]
    cols = [180, 420, 660, 900]
    designators = [["C1", "C2", "R1", "R2"], ["U2", "C3", "R3", "C4"],
                   ["R4", "U3", "C5", "C6"], ["C7", "R5", "R6", "C8"]]
    for ri, y in enumerate(rows):
        for ci, x in enumerate(cols):
            parts.append(
                {
                    "id": designators[ri][ci],
                    "body": (x, y, 92, 46),
                    "pads": [(x - 26, y + 10, 26, 26), (x + 92, y + 10, 26, 26)],
                }
            )
    # A fine-pitch IC with a row of pads, where a bridge is a realistic defect.
    ic = {"id": "U1", "body": (470, 740, 260, 74), "pads": [], "fine": True}
    for i in range(8):
        ic["pads"].append((470 + 14 + i * 30, 714, 16, 26))
    parts.append(ic)
    return parts


def draw_traces(img, rng):
    for y in range(96, H - 40, 44):
        cv2.line(img, (60, y), (W - 60, y), TRACE_DIM, 1)
    for x in range(110, W - 80, 56):
        cv2.line(img, (x, 70), (x, H - 30), TRACE_DIM, 1)
    # A few wider routed traces, so the board is not a uniform grid.
    for (x0, y0, x1, y1) in [(120, 60, 1080, 60), (120, 820, 1080, 820),
                             (100, 60, 100, 820), (1100, 60, 1100, 820)]:
        cv2.line(img, (x0, y0), (x1, y1), TRACE, 4)


def draw_part(img, part):
    for (px, py, pw, ph) in part["pads"]:
        _rect(img, px - 3, py - 3, pw + 6, ph + 6, SOLDER)
        _rect(img, px, py, pw, ph, PAD)
    bx, by, bw, bh = part["body"]
    _rect(img, bx - 4, by - 4, bw + 8, bh + 8, SILK, 1)
    _rect(img, bx, by, bw, bh, BODY)
    _rect(img, bx + 1, by + 1, bw - 2, 6, (66, 62, 58))
    # Polarity marker: a bright dot at the left end of the body.
    cv2.circle(img, (int(bx + 10), int(by + bh / 2)), 4, (238, 238, 232), -1)
    cv2.putText(img, part["id"], (int(bx), int(by - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, SILK, 1, cv2.LINE_AA)


def base_board(rng):
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = MASK
    # Faint panel texture so the surface is not perfectly flat.
    noise = rng.normal(0, 3.0, (H, W, 1)).repeat(3, axis=2)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    draw_traces(img, rng)
    for (fx, fy) in [(60, 60), (W - 60, 60), (60, H - 60)]:
        draw_fiducial(img, fx, fy)
    return img


# --- defects: each draws onto the test board and returns its box in board px ---

def d_bridge(img, parts, i_ic=2, i_pad=4):
    ic = [p for p in parts if p.get("fine")][0]
    x, y, w, h = ic["pads"][i_pad]
    x2, _, _, _ = ic["pads"][i_pad + 1]
    bw = (x2 + 16) - x + 2
    cv2.ellipse(img, (int(x + bw / 2), int(y + h / 2)), (int(bw / 2) + 2, 9), 0, 0, 360, SOLDER, -1)
    _rect(img, x + 2, y + 2, 12, h - 4, SOLDER)
    _rect(img, x2, y + 2, 14, h - 4, SOLDER)
    return (x - 4, y - 6, bw + 8, h + 12), "solder bridge", True


def d_missing(img, parts, index=6):
    part = parts[index]
    bx, by, bw, bh = part["body"]
    _rect(img, bx, by, bw, bh, MASK)
    cv2.putText(img, part["id"], (int(bx), int(by - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, SILK, 1, cv2.LINE_AA)
    return (bx - 6, by - 6, bw + 12, bh + 12), "missing component", True


def d_tombstone(img, parts, index=9):
    part = parts[index]
    bx, by, bw, bh = part["body"]
    _rect(img, bx, by, bw, bh, MASK)
    # The part stands on one end: a narrow bright metal face over the left pad.
    cv2.ellipse(img, (int(bx - 12), int(by + bh / 2)), (13, 22), 0, 0, 360, SOLDER, -1)
    _rect(img, bx - 6, by + 6, 10, bh - 12, (120, 122, 120))
    _rect(img, bx + 4, by + bh - 8, bw - 6, 6, (40, 40, 42))  # shadow where it stood
    return (bx - 30, by - 8, bw + 40, bh + 16), "tombstone", True


def d_insufficient(img, parts, index=13):
    part = parts[index]
    px, py, pw, ph = part["pads"][1]
    _rect(img, px - 3, py - 3, pw + 6, ph + 6, MASK)
    _rect(img, px + 3, py + 3, pw - 6, ph - 6, PAD)
    return (px - 5, py - 5, pw + 10, ph + 10), "insufficient solder", False


def d_wrong_polarity(img, parts, index=11):
    part = parts[index]
    bx, by, bw, bh = part["body"]
    cv2.circle(img, (int(bx + 10), int(by + bh / 2)), 6, BODY, -1)
    cv2.circle(img, (int(bx + bw - 10), int(by + bh / 2)), 4, (238, 238, 232), -1)
    return (bx - 2, by - 2, bw + 4, bh + 4), "wrong polarity", True


def d_scratch(img, rng):
    x0, y0 = 250, 560
    pts = np.array([[x0, y0], [x0 + 34, y0 + 6], [x0 + 72, y0 - 4], [x0 + 110, y0 + 8]], np.int32)
    cv2.polylines(img, [pts], False, COPPER, 3, cv2.LINE_AA)
    return (x0 - 6, y0 - 14, 124, 34), "scratch", False


def d_excess(img, parts, index=4):
    part = parts[index]
    px, py, pw, ph = part["pads"][0]
    cv2.ellipse(img, (int(px + pw / 2), int(py + ph / 2)), (int(pw * 0.9), int(ph * 0.85)),
                0, 0, 360, SOLDER, -1)
    return (px - 14, py - 10, pw + 28, ph + 20), "excess solder", False


def transform(angle_deg, scale, tx, ty):
    m = cv2.getRotationMatrix2D((W / 2, H / 2), angle_deg, scale)
    m[0, 2] += tx
    m[1, 2] += ty
    return m


def apply_view(board, m, rng, brightness, vignette_centre):
    img = cv2.warpAffine(board, m, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = vignette_centre
    r = np.sqrt(((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2)
    gain = 1.06 - 0.34 * r ** 1.4
    img = img.astype(np.float32) * (gain[..., None] * brightness)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    img += rng.normal(0, 2.6, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def project_box(box, m):
    x, y, w, h = box
    pts = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], np.float32)
    out = cv2.transform(pts.reshape(-1, 1, 2), m).reshape(-1, 2)
    x0, y0 = out.min(axis=0)
    x1, y1 = out.max(axis=0)
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(float(W), x1), min(float(H), y1)
    return [int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    parts = layout()
    golden_board = base_board(rng)
    for p in parts:
        draw_part(golden_board, p)

    test_board = golden_board.copy()
    truth = []
    for fn, kw in [
        (d_bridge, {}),
        (d_missing, {"index": 6}),
        (d_tombstone, {"index": 9}),
        (d_insufficient, {"index": 13}),
        (d_wrong_polarity, {"index": 11}),
        (d_scratch, {}),
        (d_excess, {"index": 4}),
    ]:
        if fn is d_scratch:
            box, cls, crit = fn(test_board, rng)
        else:
            box, cls, crit = fn(test_board, parts, **kw)
        truth.append({"class": cls, "box": box, "critical": crit})

    m_gold = transform(0.0, 1.0, 0.0, 0.0)
    m_test = transform(1.1, 1.025, 18.0, -12.0)
    golden = apply_view(golden_board, m_gold, rng, 1.0, (0.15 * W, 0.1 * H))
    test = apply_view(test_board, m_test, rng, 1.06, (0.85 * W, 0.9 * H))

    os.makedirs(args.out, exist_ok=True)
    cv2.imwrite(os.path.join(args.out, "golden.png"), golden)
    cv2.imwrite(os.path.join(args.out, "test.png"), test)

    defects = []
    for i, t in enumerate(truth, start=1):
        defects.append(
            {
                "id": f"G{i}",
                "class": t["class"],
                "bbox": project_box(t["box"], m_test),
                "critical": t["critical"],
            }
        )
    gt = {
        "image": "test.png",
        "golden": "golden.png",
        "size": [W, H],
        "mm_per_px": MM_W / W,
        "note": "synthetic board pair; defects injected before the test render was "
                "rotated 1.1 deg, scaled 1.025 and shifted, so boxes are in test-image pixels",
        "defects": defects,
    }
    with open(os.path.join(args.out, "ground_truth.json"), "w", encoding="utf-8") as fh:
        json.dump(gt, fh, indent=2)

    print(f"wrote {args.out}/golden.png {args.out}/test.png {args.out}/ground_truth.json")
    for d in defects:
        print(f"  {d['id']} {d['class']:<20} bbox={d['bbox']}")


if __name__ == "__main__":
    main()
