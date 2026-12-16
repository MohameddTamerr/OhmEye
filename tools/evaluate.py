"""Run the pipeline on the synthetic pair and score it against ground truth.

    python tools/evaluate.py --examples examples [--threshold 34] [--min-area 60]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcbinspect.pipeline import InspectionConfig, inspect_pair  # noqa: E402
from pcbinspect.render import annotate, diff_plate  # noqa: E402
from pcbinspect.score import evaluate, load_ground_truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default="examples")
    ap.add_argument("--threshold", type=float, default=30.0)
    ap.add_argument("--min-area", type=int, default=40)
    ap.add_argument("--align-mode", default="fiducial_orb")
    ap.add_argument("--sidecar", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--save-annotated", default=None)
    args = ap.parse_args()

    golden = cv2.imread(os.path.join(args.examples, "golden.png"))
    test = cv2.imread(os.path.join(args.examples, "test.png"))
    gt = load_ground_truth(os.path.join(args.examples, "ground_truth.json"))

    sidecar = None
    if args.sidecar:
        from pcbinspect.classify import load_sidecar

        sidecar = load_sidecar(args.sidecar)

    cfg = InspectionConfig(
        threshold=args.threshold,
        min_area=args.min_area,
        align_mode=args.align_mode,
        sidecar=sidecar,
        mm_per_px=gt.get("mm_per_px"),
    )
    res = inspect_pair(golden, test, cfg)
    score = evaluate(res.findings, gt["defects"], mm_per_px=gt.get("mm_per_px"))

    print("ALIGNMENT")
    for k, v in res.alignment.to_dict().items():
        print(f"  {k:<10} {v}")
    print(f"\nRUN  {len(res.findings)} findings  threshold={res.threshold}  "
          f"min_area={res.min_area}  {res.elapsed_ms:.0f} ms")
    print(f"VERDICT  {res.verdict}")
    print(f"  {res.impression}\n")

    print("FINDINGS")
    print(f"  {'id':<4}{'class':<21}{'conf':>5}  {'source':<10}{'area':>6}{'peak':>6}{'elong':>7}  bbox")
    for f in res.findings:
        print(f"  F{f.index:02d}  {f.class_name:<21}{f.confidence:>5.2f}  {f.class_source:<10}"
              f"{f.area_px:>6}{f.peak_diff:>6.0f}{f.elongation:>7.2f}  {f.bbox}")

    print("\nSCORE")
    det = score["detection"]
    print(f"  detection    tp={det['tp']} fp={det['fp']} fn={det['fn']} "
          f"absorbed={det['absorbed_multi_blob']}  "
          f"precision={det['precision']} recall={det['recall']} f1={det['f1']}")
    cls = score["classification"]
    print(f"  class match  {cls['correct']}/{cls['of_matched']}  accuracy={cls['accuracy']}")
    print(f"  position     mean {score['position_error_px']['mean']} px "
          f"({score.get('position_error_mm', {}).get('mean')} mm), "
          f"max {score['position_error_px']['max']} px")
    print("\n  per class")
    print(f"    {'class':<21}{'truth':>6}{'pred':>6}{'tp':>4}{'fp':>4}{'fn':>4}{'prec':>7}{'rec':>7}")
    for c, m in score["per_class"].items():
        print(f"    {c:<21}{m['truth']:>6}{m['predicted']:>6}{m['tp']:>4}{m['fp']:>4}"
              f"{m['fn']:>4}{str(m['precision']):>7}{str(m['recall']):>7}")
    if score["missed_truth"]:
        print("\n  missed:", json.dumps(score["missed_truth"]))
    if score["unmatched_predictions"]:
        print("  false positives:", json.dumps(score["unmatched_predictions"]))

    if args.save_annotated:
        cv2.imwrite(args.save_annotated, annotate(test, res.findings))
        print(f"\nwrote {args.save_annotated}")
    if args.json_out:
        payload = {
            "alignment": res.alignment.to_dict(),
            "verdict": res.verdict,
            "impression": res.impression,
            "threshold": res.threshold,
            "min_area": res.min_area,
            "elapsed_ms": round(res.elapsed_ms, 1),
            "findings": [f.to_dict() for f in res.findings],
            "score": score,
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
