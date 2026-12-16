"""OhmEye PCB inspection.

Upload a board photo to compare against a matching reference and inspect
the locations of potential defects.

    streamlit run app.py
"""

from __future__ import annotations

import base64
import io
import json
import os
from html import escape
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from pcbinspect.align import align
from pcbinspect.pipeline import InspectionConfig, inspect_pair
from pcbinspect.reference import find_reference
from pcbinspect.render import annotate, diff_plate, labelled, magnify
from pcbinspect.score import evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "examples")

# His trained model, as delivered. The app runs it when the file is there.
MODELS = Path(HERE) / "models"
DEFAULT_MODEL = MODELS / "random_forest_t10_bg.joblib"
REFERENCES = Path(HERE) / "data" / "PCB_USED"

ASSETS = Path(HERE) / "assets"
BOARD_FORMATS = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]


@st.cache_data(show_spinner=False)
def image_url(name: str) -> str:
    encoded = base64.b64encode((ASSETS / name).read_bytes()).decode("ascii")
    return f"data:image/webp;base64,{encoded}"


def plate(image: str, alt: str, title: str, meta: str):
    h(f'<figure class="ohm-plate"><figcaption class="ohm-plate-header">'
      f'<strong>{escape(title)}</strong><span>{escape(meta)}</span></figcaption>'
      f'<img class="ohm-image" src="{image}" alt="{escape(alt)}"></figure>')


def uploaded_plate(board, title: str):
    height, width = board.shape[:2]
    if max(height, width) > 1600:
        scale = 1600 / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        board = cv2.resize(board, size, interpolation=cv2.INTER_AREA)
    plate(board_image_url(board), title, title, f"{width} × {height} px")


def board_image_url(board) -> str:
    encoded = cv2.imencode(".webp", board, [cv2.IMWRITE_WEBP_QUALITY, 92])[1]
    return f"data:image/webp;base64,{base64.b64encode(encoded).decode('ascii')}"


def inspection_viewer(board, findings):
    height, width = board.shape[:2]
    selector = ""
    if findings:
        options = "".join(
            f'<option value="{f.index}" data-x="{f.x / width}" data-y="{f.y / height}" '
            f'data-w="{f.w / width}" data-h="{f.h / height}">'
            f'F{f.index:02d} · {escape(f.class_name.replace("_", " "))}</option>'
            for f in findings
        )
        selector = (
            '<label class="ohm-finding-select"><span>Go to defect</span>'
            '<select data-finding-select><option value="">Choose a defect</option>'
            f'{options}</select></label>'
        )
    st.html(f"""
        <section class="ohm-plate ohm-viewer" data-ohm-viewer aria-label="Board magnifier">
            <div class="ohm-plate-header">
                <strong>Annotated test board</strong><span>{width} × {height} px</span>
            </div>
            <div class="ohm-viewer-toolbar">
                <div class="ohm-zoom-controls" role="group" aria-label="Magnification">
                    <button type="button" data-zoom-action="out" aria-label="Zoom out">−</button>
                    <output data-zoom-level aria-live="polite">100%</output>
                    <button type="button" data-zoom-action="in" aria-label="Zoom in">+</button>
                    <button type="button" data-zoom-action="fit" aria-label="Fit board">Fit</button>
                </div>
                {selector}
            </div>
            <div class="ohm-board-viewport" data-board-viewport tabindex="0"
                 role="region" aria-label="Zoomable board image"
                 aria-describedby="board-viewer-help">
                <div class="ohm-board-stage" data-board-stage>
                    <img data-board-image draggable="false" src="{board_image_url(board)}"
                         alt="Board under test with numbered boxes around detected findings">
                </div>
            </div>
            <p class="ohm-viewer-help" id="board-viewer-help">Zoom in, then drag or scroll to move around the board.</p>
        </section>
    """)


def switch_board_source(use_example: bool):
    st.session_state["use_example"] = use_example
    st.session_state["upload_generation"] = st.session_state.get("upload_generation", 0) + 1
    st.session_state.pop("sel", None)
    st.session_state.pop("scan_params", None)


def on_board_upload():
    st.session_state["use_example"] = False
    st.session_state.pop("sel", None)
    st.session_state.pop("scan_params", None)


def h(html: str):
    st.markdown(html, unsafe_allow_html=True)


def kv_block(title: str, rows: list):
    body = "".join(f'<div><span class="k">{escape(k)}</span>{escape(str(v))}</div>' for k, v in rows)
    h(f'<div class="kicker">{escape(title)}</div><div class="kv">{body}</div>')


def read_upload(uploaded):
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    if data.size:
        try:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except cv2.error:
            pass
    return None


def available_models():
    trained = {
        path.stem.replace("_", " "): str(path)
        for path in sorted(MODELS.glob("*.joblib"))
        if path.is_file() and path != DEFAULT_MODEL
    }
    if DEFAULT_MODEL.is_file():
        trained = {"Random Forest": str(DEFAULT_MODEL), **trained}
    return trained


@st.cache_data(show_spinner=False, max_entries=12)
def match_uploaded_board(test_bytes: bytes, reference_files: tuple) -> str | None:
    test = cv2.imdecode(np.frombuffer(test_bytes, np.uint8), cv2.IMREAD_COLOR)
    if test is None:
        return None
    references = {}
    for filename, _ in reference_files:
        image = cv2.imread(filename, cv2.IMREAD_REDUCED_COLOR_2)
        if image is not None:
            references[filename] = image
    return find_reference(test, references)


@st.cache_data(show_spinner=False, max_entries=12)
def run_inspection(golden_bytes, test_bytes, params: dict):
    golden = cv2.imdecode(np.frombuffer(golden_bytes, np.uint8), cv2.IMREAD_COLOR)
    test = cv2.imdecode(np.frombuffer(test_bytes, np.uint8), cv2.IMREAD_COLOR)
    cfg = InspectionConfig(**params)
    return inspect_pair(golden, test, cfg)


def main():
    st.set_page_config(page_title="OhmEye · PCB inspection", layout="wide",
                       page_icon=str(ASSETS / "ohmeye-icon.png"), initial_sidebar_state="collapsed")
    st.html(ASSETS / "inspection.css")
    viewer_script = (ASSETS / "board-viewer.js").read_text(encoding="utf-8")
    st.html(
        f'<header class="ohm-brand"><img src="{image_url("ohmeye-lockup.webp")}" '
        'alt="OhmEye" width="166" height="43">'
        '<button type="button" data-ohm-fullscreen>Full screen</button>'
        '<span data-ohm-fullscreen-status role="status"></span></header>'
        f'<script>{viewer_script}</script>',
        unsafe_allow_javascript=True,
    )
    h('<section class="ohm-intro"><h1>PCB inspection</h1>'
      '<p>Upload one board photo and check it for defects.</p></section>')

    use_example = st.session_state.get("use_example", False)
    generation = st.session_state.get("upload_generation", 0)
    models = available_models()
    model_options = {**models, "Rules-based comparison": None}
    model_name = next(iter(model_options))
    with st.container(key="board_setup"):
        inputs, preview = st.columns([1, 3], gap="medium")
        controls = inputs.container(key="board_inputs")
        with controls:
            h('<h2 class="ohm-section-title">Board photo</h2>')
            test_up = st.file_uploader("Board photo", type=BOARD_FORMATS, label_visibility="collapsed",
                                       key=f"test_{generation}", on_change=on_board_upload)
            if len(models) > 1:
                model_name = st.selectbox("Inspection model", model_options)
            inspect_clicked = st.button("Inspect board", width="stretch", type="primary",
                                        disabled=test_up is None and not use_example)
            if use_example or test_up is not None:
                st.button("Clear board", width="stretch",
                          on_click=switch_board_source, args=(False,))
            else:
                st.button("Try example", width="stretch",
                          on_click=switch_board_source, args=(True,))
            if use_example:
                st.caption("Using the bundled example.")

    with st.container(key="inspection_settings"), st.expander("Inspection settings"):
        technique, classification, scoring = st.columns(3, gap="medium")
        with technique:
            st.markdown("### Difference detection")
            threshold = st.slider("Threshold (Lab diff units)", 5, 120, 30, 1,
                                  help="Lower values detect smaller differences, including noise.")
            min_area = st.slider("Minimum blob area (px)", 5, 800, 40, 5,
                                 help="Ignore differences smaller than this area.")
            merge_gap = st.slider("Merge gap (px)", 0, 30, 7, 1)
            blur = st.select_slider("Pre-blur", options=[0, 3, 5, 7, 9], value=5)
            align_mode = st.selectbox("Alignment", ["fiducial_orb", "full_orb", "ecc"],
                                      format_func={
                                          "fiducial_orb": "ORB on fiducials",
                                          "full_orb": "ORB full frame",
                                          "ecc": "ECC only",
                                      }.__getitem__)
            local_norm = st.checkbox("Normalise local lighting", value=True)
            refine = st.checkbox("ECC polish after matching", value=False)
        with classification:
            st.markdown("### Reference and classifier")
            golden_up = st.file_uploader("Reference photo (optional)", type=BOARD_FORMATS,
                                         key=f"golden_{generation}", on_change=on_board_upload,
                                         help="Use a known-good photo of the same board design.")
            if len(models) <= 1:
                model_name = st.selectbox("Inspection model", model_options)
            sidecar_up = st.file_uploader("Class overrides (JSON or CSV)", type=["json", "csv"],
                                          help="Overrides for the rules classifier, keyed F01, F02, and so on.")
        with scoring:
            st.markdown("### Ground truth")
            gt_up = st.file_uploader("Ground truth JSON (optional)", type=["json"])
            compare_gt = st.checkbox("Score against ground truth", value=False)
            mm_px = st.number_input("Scale (mm per px)", min_value=0.0, value=0.0, step=0.001,
                                    format="%.4f", help="Add a scale to show positions in millimetres.")

    if use_example:
        test_file = Path(EXAMPLES) / "test.png"
        test = cv2.imread(str(test_file))
        if test is None:
            controls.error("The bundled example is unavailable.")
            return
        test_bytes = test_file.read_bytes()
    elif test_up is not None:
        test = read_upload(test_up)
        if test is None:
            controls.error("This photo could not be opened. Choose a valid image file.")
            return
        test_bytes = test_up.getvalue()
    else:
        with preview:
            plate(image_url("example-preview.webp"),
                  "Synthetic green circuit board with copper pads and dark components",
                  "Example board", "1200 × 860 px")
        return

    sidecar = None
    if sidecar_up is not None:
        try:
            raw = sidecar_up.getvalue().decode("utf-8")
            if sidecar_up.name.lower().endswith(".csv"):
                import csv

                rows = list(csv.DictReader(io.StringIO(raw)))
                sidecar = {(r.get("id") or "").strip().upper(): r.get("class", "").strip() for r in rows}
                sidecar = {k: {"class": v, "confidence": 0.9} for k, v in sidecar.items() if k}
            else:
                sidecar = json.loads(raw)
                sidecar = {str(k).upper(): ({"class": v, "confidence": 0.9} if isinstance(v, str) else v)
                           for k, v in sidecar.items()}
        except Exception as exc:
            st.warning(f"Sidecar not readable: {exc}")

    params = dict(threshold=float(threshold), min_area=int(min_area), merge_gap=int(merge_gap),
                  blur_ksize=int(blur), align_mode=align_mode, local_norm=bool(local_norm),
                  refine=bool(refine), sidecar=sidecar,
                  model_path=model_options[model_name])
    previous_params = st.session_state.get("scan_params")
    if inspect_clicked or (use_example and previous_params is None):
        st.session_state["scan_params"] = params
        st.session_state.pop("sel", None)
    elif previous_params != params:
        with preview:
            uploaded_plate(test, "Board under test")
        return

    with preview:
        try:
            with st.spinner("Inspecting board…"):
                if use_example:
                    reference = Path(EXAMPLES) / "golden.png"
                    golden_bytes = reference.read_bytes()
                    source = "Bundled example"
                elif golden_up is not None:
                    custom = read_upload(golden_up)
                    if custom is None:
                        controls.error("Could not open the reference photo.")
                        uploaded_plate(test, "Board under test")
                        return
                    alignment = align(custom, test, mode="full_orb")
                    if not (alignment.ok and alignment.residual <= 26.0):
                        controls.warning("Could not match these photos. Use a known-good photo of the same board.")
                        uploaded_plate(test, "Board under test")
                        return
                    golden_bytes = golden_up.getvalue()
                    source = "Custom reference"
                else:
                    reference_files = tuple(
                        (str(path), path.stat().st_mtime_ns)
                        for path in sorted(REFERENCES.glob("*"))
                        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
                    )
                    match = match_uploaded_board(test_bytes, reference_files)
                    if match is None:
                        controls.warning("No matching reference found. Add a known-good photo in Inspection settings.")
                        uploaded_plate(test, "Board under test")
                        return
                    reference = Path(match)
                    golden_bytes = reference.read_bytes()
                    source = f"Matched reference {reference.name}"
                result = run_inspection(golden_bytes, test_bytes, params)
        except (OSError, cv2.error, ValueError):
            controls.error("Could not complete the inspection. Try a clear photo of the full board.")
            uploaded_plate(test, "Board under test")
            return

        if not result.alignment.ok or (params["model_path"] and not result.model_info):
            controls.warning("Could not complete a reliable inspection with the selected method.")
            uploaded_plate(test, "Board under test")
            return

        sel = st.session_state.get("sel")
        if sel is not None and not any(f.index == sel for f in result.findings):
            sel = None
            st.session_state.pop("sel", None)

        board_img = result.board if result.board is not None else test
        annotated = annotate(board_img, result.findings, selected=sel)
        inspection_viewer(annotated, result.findings)
    with controls:
        if result.findings:
            st.error(f"**FAIL** · {len(result.findings)} potential defects flagged.")
            names = {"short": "Short circuit"}
            st.caption(" · ".join(
                f"{names.get(name, name.replace('_', ' ').capitalize())} ({count})"
                for name, count in result.counts().items()
            ))
        else:
            st.success("**SUCCESS** · No defects detected.")
        st.caption(source)

    with st.container(key="report"), st.expander("Inspection report"):
        engine = escape(model_name)
        h(f'<div class="kicker">{escape(source)} &middot; {len(result.findings)} findings &middot; '
          f'{result.critical_count} critical &middot; {engine} &middot; {result.elapsed_ms:.0f} ms</div>')
        render_report(result, board_img, sel, gt_up, use_example, compare_gt, mm_px)


def render_report(result, board_img, sel, gt_up, use_example, compare_gt, mm_px):
    gt = read_ground_truth(gt_up, use_example)
    scale = (gt or {}).get("mm_per_px") or mm_px or None
    v_col, pr_col, tech_col = st.columns([1.0, 1.15, 1.0], gap="medium")

    with v_col:
        cls = {"PASS": "pass", "FAIL": "fail"}.get(result.verdict, "")
        h(f'<div class="verdict"><div class="kicker">Impression</div>'
          f'<div class="v {cls}">{result.verdict}</div>'
          f'<div class="n">{escape(result.impression)}</div></div>')

    with pr_col:
        h('<div class="kicker">Precision and recall</div>')
        if compare_gt and gt is not None:
            score = evaluate(result.findings, gt["defects"], mm_per_px=scale)
            det = score["detection"]
            h(f'<table class="pr"><tr><th>DETECTION</th><th>TP</th><th>FP</th><th>FN</th>'
              f'<th>PREC</th><th>REC</th></tr>'
              f'<tr><td>{score["iou_threshold"]:.2f} IoU match</td>'
              f'<td class="num">{det["tp"]}</td><td class="num">{det["fp"]}</td>'
              f'<td class="num">{det["fn"]}</td>'
              f'<td class="num">{fmt(det["precision"])}</td><td class="num">{fmt(det["recall"])}</td>'
              f'</tr></table>')
            acc = score["classification"]
            pos = score["position_error_px"]
            h(f'<div class="kv" style="margin-top:.35rem">class match {acc["correct"]}/{acc["of_matched"]}'
              f' &nbsp; position error {fmt(pos["mean"])} px mean, {fmt(pos["max"])} max</div>')
            rows = "".join(
                f'<tr><td>{escape(c)}</td><td class="num">{m["truth"]}</td><td class="num">{m["tp"]}</td>'
                f'<td class="num">{fmt(m["precision"])}</td><td class="num">{fmt(m["recall"])}</td></tr>'
                for c, m in score["per_class"].items() if m["truth"])
            h(f'<table class="pr" style="margin-top:.5rem"><tr><th>CLASS</th><th>TRUE</th><th>HIT</th>'
              f'<th>PREC</th><th>REC</th></tr>{rows}</table>')
        else:
            h('<div class="finding-note">Enable scoring in Inspection settings to compare the findings '
              'with ground truth. Uploaded boards need a ground truth file.</div>')

    with tech_col:
        al = result.alignment
        tech_rows = [("alignment", al.method)]
        if result.board is None:
            tech_rows += [
                ("matches", f"{al.inliers} inliers / {al.matches}"),
                ("rms", f"{al.rms_px:.2f} px"),
                ("overlay", f"{al.residual:.1f}"),
                ("fiducials", f"{al.fiducials} found"),
            ]
        else:
            tech_rows += [
                ("mask", "min_thr 10, open 3, close 9"),
                ("frame", "aligned to golden board"),
            ]
        tech_rows += [
            ("threshold", f"{result.threshold:.0f}"),
            ("min area", f"{result.min_area} px"),
            ("scale", f"{scale:.4f} mm/px" if scale else "not set"),
        ]
        kv_block("Technique", tech_rows)
        if result.model_info:
            mi = result.model_info
            kv_block("Model", [
                ("file", os.path.basename(str(mi.get("path", "")))),
                ("estimator", str(mi.get("estimator", ""))),
                ("features", str(mi.get("n_features_in", ""))),
                ("trees", str(mi.get("n_estimators", ""))),
                ("classes", ", ".join(mi.get("classes", []))),
                ("candidates", f"{result.candidates}"),
                ("background", f"{result.dropped_background} dropped"),
            ])
        if result.model_note:
            if result.model_info:
                st.caption(result.model_note)
            else:
                st.warning(result.model_note)
        if not al.ok:
            st.warning("The plates did not align. Treat every finding below as a raw pixel "
                       "difference, not a defect.")

    # --- findings ---------------------------------------------------------
    h('<div class="hairline"></div>')
    h('<h3 class="ohm-section-title">Findings</h3>')
    if not result.findings:
        h('<div class="finding-note">Nothing above the current threshold and minimum area. '
          'A pass is only as good as the threshold you set.</div>')
    else:
        with st.container(key="findings", horizontal=True, gap="small"):
            for f in result.findings:
                label = f"F{f.index:02d} · {f.class_name}"
                st.button(label, key=f"pick{f.index}",
                          type="primary" if f.index == sel else "secondary",
                          on_click=select_finding, args=(f.index,))
        counts = result.counts()
        h('<div class="hairline"></div>')
        h('<div class="kicker">Counts by class</div>')
        rows = "".join(
            f'<tr><td>{escape(k)}</td><td class="num">{v}</td></tr>' for k, v in counts.items()
        )
        h(f'<table class="pr" style="max-width:22rem">{rows}</table>')

    # --- magnify ----------------------------------------------------------
    if result.findings and sel is not None:
        f = next(x for x in result.findings if x.index == sel)
        h('<div class="hairline"></div>')
        t_tile, g_tile = magnify(board_img, result.warped_golden, f, out_size=420)
        c1, c2, c3 = st.columns([1, 1, 1.5], gap="large")
        with c1:
            st.image(cv2.cvtColor(labelled(t_tile, f"TEST  F{f.index:02d}"), cv2.COLOR_BGR2RGB),
                     width="stretch")
        with c2:
            st.image(cv2.cvtColor(labelled(g_tile, "GOLDEN", "same region"), cv2.COLOR_BGR2RGB),
                     width="stretch")
        with c3:
            pos = f"({f.cx:.0f}, {f.cy:.0f}) px"
            if scale:
                pos += f" · ({f.cx * scale:.1f}, {f.cy * scale:.1f}) mm"
            kv_block(f"Finding F{f.index:02d}", [
                ("class", f.class_name),
                ("severity", f.severity),
                ("confidence", f"{f.confidence:.2f} from {f.class_source}"),
                ("position", pos),
                ("box", f"{f.w}×{f.h} px"),
                ("area", f"{f.area_px} px"),
                ("peak diff", f"{f.peak_diff:.0f}"),
                ("polarity", f.polarity),
                ("note", f.note),
            ])

    # --- difference plate + export ---------------------------------------
    h('<div class="hairline"></div>')
    d1, d2 = st.columns([2.4, 1], gap="large")
    with d1:
        plate = diff_plate(result.diff, result.findings, selected=sel)
        st.image(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB), width="stretch")
        st.caption("The difference plate: ink marks where the two boards disagree, paper where they match.")
    with d2:
        payload = {
            "verdict": result.verdict,
            "impression": result.impression,
            "alignment": result.alignment.to_dict(),
            "threshold": result.threshold,
            "min_area": result.min_area,
            "findings": [f.to_dict() for f in result.findings],
        }
        st.download_button("Download findings (JSON)", data=json.dumps(payload, indent=2),
                           file_name="findings.json", mime="application/json", width="stretch")
        if result.model_info:
            names = ", ".join(c for c in result.model_info.get("classes", []) if c != "background")
            h(f'<div class="finding-note" style="margin-top:.8rem"><strong>Model classes</strong><br>'
              f'{escape(names)}. The report excludes findings classified as background.</div>')
        else:
            h('<div class="finding-note" style="margin-top:.8rem"><strong>What it can name on its '
              'own:</strong> solder bridge, missing component, tombstone, insufficient solder, excess '
              'solder, scratch, and a polarity mark that moved. <strong>What it cannot:</strong> a wrong '
              'part, a wrong value, a reversed diode that kept its dot, or anything that needs the BOM. '
              'Those come from your model through the sidecar.</div>')


def fmt(v):
    return "&ndash;" if v is None else f"{v:.2f}"


def select_finding(index: int):
    st.session_state["sel"] = None if st.session_state.get("sel") == index else index


def read_ground_truth(upload, use_example: bool):
    example = Path(EXAMPLES) / "ground_truth.json"
    if upload is None and not (use_example and example.is_file()):
        return None
    try:
        raw = upload.getvalue() if upload is not None else example.read_bytes()
        data = json.loads(raw)
        defects = data["defects"]
        if not isinstance(defects, list) or any(
            not isinstance(defect["class"], str)
            or not isinstance(defect["bbox"], list)
            or len(defect["bbox"]) != 4
            or not all(type(value) in (int, float) for value in defect["bbox"])
            for defect in defects
        ):
            raise ValueError("Invalid defect list")
        scale = data.get("mm_per_px")
        if scale is not None and (type(scale) not in (int, float) or scale < 0):
            raise ValueError("Invalid scale")
        return data
    except (OSError, KeyError, TypeError, ValueError):
        st.warning("Ground truth could not be read. Use a JSON file with a defects list, "
                   "each containing a class and a four-number bbox.")
        return None


if __name__ == "__main__":
    main()
