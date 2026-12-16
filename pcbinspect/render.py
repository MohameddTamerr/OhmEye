"""Draw the report: annotated board, magnified crops, diff plate."""

from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ACCENT_RGB = (31, 78, 121)      # deep blue, the only accent
INK_RGB = (26, 26, 24)
PAPER_RGB = (246, 243, 236)
CRIT_RGB = (168, 55, 40)        # used for critical marks only, sparingly
CRIT_OUTLINE_RGB = (255, 126, 110)

_FONT_CANDIDATES = {
    "serif": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"],
    "serif_bold": ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"],
    "mono": ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"],
}


def _font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES[kind]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def annotate(
    test_bgr: np.ndarray,
    findings: list,
    selected: int | None = None,
    show_labels: bool = True,
) -> np.ndarray:
    """Numbered boxes over the test board. Selected finding takes the accent."""
    rgb = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    scale = max(1.0, img.width / 1200.0)
    lw = max(1, int(round(2 * scale)))
    f_id = _font("mono", int(round(15 * scale)))
    f_tag = _font("serif", int(round(12 * scale)))

    for f in findings:
        x0, y0 = f.x, f.y
        x1, y1 = f.x + f.w, f.y + f.h
        is_sel = selected is not None and f.index == selected
        crit = f.severity == "critical"
        if is_sel:
            colour = ACCENT_RGB
        elif crit:
            colour = CRIT_RGB
        else:
            colour = (255, 255, 255)

        if is_sel:
            draw.rectangle([x0 - 5 * scale, y0 - 5 * scale, x1 + 5 * scale, y1 + 5 * scale],
                           outline=colour + (255,), width=lw + 1)
        outline = CRIT_OUTLINE_RGB if crit and not is_sel else colour
        if crit and not is_sel:
            draw.rectangle([x0 - lw, y0 - lw, x1 + lw, y1 + lw],
                           outline=INK_RGB + (255,), width=lw)
        draw.rectangle([x0, y0, x1, y1], outline=outline + (255,), width=lw)

        if not show_labels:
            continue
        label = f"F{f.index:02d}"
        tw = draw.textlength(label, font=f_id)
        pad_x, pad_y = 5 * scale, 3 * scale
        bx0 = max(0, x0 - lw)
        by0 = max(0, y0 - (16 * scale + pad_y))
        draw.rectangle([bx0, by0, bx0 + tw + 2 * pad_x, by0 + 16 * scale + pad_y], fill=colour + (235,))
        ink = (255, 255, 255) if colour != (255, 255, 255) else INK_RGB
        draw.text((bx0 + pad_x, by0 + pad_y - 1), label, font=f_id, fill=ink + (255,))

        # Class tag under the box, only for the selection: the list carries the rest.
        if is_sel:
            tag = f.class_name
            draw.text((x0, y1 + 6 * scale), tag, font=f_tag, fill=colour + (255,))

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def magnify(
    test_bgr: np.ndarray,
    golden_bgr: np.ndarray,
    finding,
    out_size: int = 360,
    pad_frac: float = 0.45,
) -> tuple:
    """Return (test crop, golden crop) of one finding, scaled to out_size."""
    pad = int(max(finding.w, finding.h) * pad_frac) + 8
    h, w = test_bgr.shape[:2]
    x0, y0 = max(0, finding.x - pad), max(0, finding.y - pad)
    x1, y1 = min(w, finding.x + finding.w + pad), min(h, finding.y + finding.h + pad)
    if x1 <= x0 or y1 <= y0:
        blank = np.full((out_size, out_size, 3), 24, np.uint8)
        return blank, blank.copy()

    def tile(src, draw_box: bool):
        crop = src[y0:y1, x0:x1].copy()
        if crop.size == 0:
            return np.full((out_size, out_size, 3), 24, np.uint8)
        ch, cw = crop.shape[:2]
        zoom = out_size / max(ch, cw)
        interp = cv2.INTER_AREA if zoom < 1 else (cv2.INTER_NEAREST if zoom >= 3 else cv2.INTER_CUBIC)
        target = (max(1, round(cw * zoom)), max(1, round(ch * zoom)))
        crop = cv2.resize(crop, target, interpolation=interp)
        canvas = np.full((out_size, out_size, 3), 18, np.uint8)
        oy = (out_size - crop.shape[0]) // 2
        ox = (out_size - crop.shape[1]) // 2
        canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        if draw_box:
            bx0 = ox + int((finding.x - x0) * zoom)
            by0 = oy + int((finding.y - y0) * zoom)
            bx1 = bx0 + max(2, int(finding.w * zoom))
            by1 = by0 + max(2, int(finding.h * zoom))
            cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (255, 255, 255), 1)
        # Corner ticks, like a plate.
        for (px, py, dx, dy) in ((0, 0, 1, 1), (out_size - 1, 0, -1, 1),
                                 (0, out_size - 1, 1, -1), (out_size - 1, out_size - 1, -1, -1)):
            cv2.line(canvas, (px, py), (px + dx * 14, py), (90, 90, 90), 1)
            cv2.line(canvas, (px, py), (px, py + dy * 14), (90, 90, 90), 1)
        return canvas

    return tile(test_bgr, True), tile(golden_bgr, False)


def diff_plate(absdiff: np.ndarray, findings: list, selected: int | None = None) -> np.ndarray:
    """The difference image as a two-tone plate with the same boxes."""
    amp = np.clip(absdiff.astype(np.float32) * 2.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(amp, cv2.COLORMAP_BONE)
    heat = 255 - heat  # ink on paper, not a glowing screen
    for f in findings:
        colour = (121, 78, 31) if f.index == selected else (235, 235, 235)
        cv2.rectangle(heat, (f.x, f.y), (f.x + f.w, f.y + f.h), colour, 1)
    return heat


def labelled(img_bgr: np.ndarray, text: str, sub: str = "") -> np.ndarray:
    """Small caption strip under a tile, in the report's voice."""
    h, w = img_bgr.shape[:2]
    strip = np.full((34, w, 3), PAPER_RGB[::-1], np.uint8)
    rgb = cv2.cvtColor(np.vstack([img_bgr, strip]), cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    draw.text((8, h + 8), text, font=_font("mono", 13), fill=INK_RGB)
    if sub:
        tw = draw.textlength(text, font=_font("mono", 13))
        draw.text((14 + tw, h + 8), sub, font=_font("serif", 12), fill=(90, 88, 84))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
