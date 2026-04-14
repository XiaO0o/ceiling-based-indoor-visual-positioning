from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from evaluation_utils import parse_combinations, read_csv_rows, safe_float, summarize_eval_rows, write_csv
from quality_aware_hierarchical_fusion import QualityAwareHierarchicalFusion


def _resolve_query(data_root: Path, row: Dict[str, str]) -> Path:
    query_path = str(row.get("query_path") or "").strip()
    if query_path:
        p = Path(query_path)
        return p if p.is_absolute() else (data_root / p)
    building = str(row.get("building") or "").strip()
    corridor = str(row.get("corridor_id") or row.get("corridor") or "").strip()
    image_name = str(row.get("image_name") or row.get("query_image") or "").strip()
    return data_root / building / corridor / "Test" / image_name


def _avg(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _summary_row(label: str, rows: List[Dict], capture_device: str = "") -> Dict:
    summary = summarize_eval_rows(rows)
    return {
        "combo": label,
        **({"capture_device": capture_device} if capture_device else {}),
        **summary,
        "avg_used_models": _avg([float(r.get("used_models", 0.0)) for r in rows]),
        "avg_fusion_confidence": _avg([float(r.get("fusion_confidence", 0.0)) for r in rows]),
        "avg_scene_consensus": _avg([float(r.get("scene_consensus", 0.0)) for r in rows]),
        "avg_clip_delta_m": _avg([float(r.get("clip_delta_m", 0.0)) for r in rows]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ceiling Localization cross-device evaluation with Stage2 ensemble.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--feature_root", required=True, help="Base feature root containing extractor folders")
    parser.add_argument("--output_root", required=True, help="Suggested: results/cross_device_qahf")
    parser.add_argument("--test_gt_csv", default="", help="Default: <data_root>/global_meta/all_test_gt.csv")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--method", choices=["nearest", "weighted"], default="weighted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--combos", default="")
    parser.add_argument("--label", default="qahf")
    parser.add_argument("--fusion_temperature", type=float, default=0.4)
    parser.add_argument("--fusion_dominance_ratio", type=float, default=1.45)
    parser.add_argument("--candidate_topk", type=int, default=5)
    parser.add_argument("--disable_candidate_refinement", action="store_true")
    parser.add_argument("--disable_scene_bound_clip", action="store_true")
    parser.add_argument("--scene_bound_margin_m", type=float, default=0.5)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    feature_root = Path(args.feature_root)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    gt_csv = Path(args.test_gt_csv) if args.test_gt_csv else (data_root / "global_meta" / "all_test_gt.csv")
    gt_rows = read_csv_rows(gt_csv)

    runner = QualityAwareHierarchicalFusion(
        data_root=data_root,
        feature_root=feature_root,
        combos=parse_combinations(args.combos),
        device=args.device,
        topk=args.topk,
        method=args.method,
        fusion_temperature=args.fusion_temperature,
        fusion_dominance_ratio=args.fusion_dominance_ratio,
        candidate_refinement=not args.disable_candidate_refinement,
        candidate_topk=args.candidate_topk,
        scene_bound_clip=not args.disable_scene_bound_clip,
        scene_bound_margin_m=args.scene_bound_margin_m,
        label=args.label,
    )

    all_rows: List[Dict] = []
    for row in gt_rows:
        query_path = _resolve_query(data_root, row)
        gt_building = str(row.get("building") or "").strip()
        gt_corridor = str(row.get("corridor_id") or row.get("corridor") or "").strip()
        gt_dist = safe_float(row.get("gt_distance_m"))
        capture_device = str(row.get("capture_device") or "default").strip() or "default"
        pred = runner.localize_path(query_path, topk_report_n=max(5, args.topk))
        dist_est = safe_float(pred.get("dist_est_m"))
        abs_err = None
        if dist_est is not None and gt_dist is not None:
            abs_err = abs(float(dist_est) - float(gt_dist))

        all_rows.append(
            {
                "combo": args.label,
                "extractor": "ensemble",
                "matcher": "stage2",
                "query_image": str(row.get("image_name") or ""),
                "query_path": str(query_path),
                "capture_device": capture_device,
                "gt_building": gt_building,
                "gt_corridor": gt_corridor,
                "gt_dist_m": gt_dist,
                "pred_building": pred.get("pred_building", ""),
                "pred_corridor": pred.get("pred_corridor", ""),
                "dist_est_m": dist_est,
                "abs_err_m": abs_err,
                "correct_building": int(pred.get("pred_building", "") == gt_building),
                "correct_corridor": int(pred.get("pred_corridor", "") == gt_corridor),
                "best_ref_filename": pred.get("best_ref_filename", ""),
                "best_inliers": pred.get("best_inliers", 0),
                "best_avg_conf": pred.get("best_avg_conf", 0.0),
                "best_similarity": pred.get("best_similarity", 0.0),
                "feature_ms": pred.get("feature_ms", 0.0),
                "retrieval_ms": pred.get("retrieval_ms", 0.0),
                "match_ms": pred.get("match_ms", 0.0),
                "total_ms": pred.get("total_ms", 0.0),
                "success": int(bool(pred.get("success", False))),
                "error": pred.get("error", ""),
                "method": args.method,
                "used_models": pred.get("used_models", 0),
                "fusion_confidence": pred.get("confidence", 0.0),
                "scene_consensus": pred.get("scene_consensus", 0.0),
                "clip_delta_m": pred.get("clip_delta_m", 0.0),
            }
        )

    combo_summary_rows = [_summary_row(args.label, all_rows)]
    device_summary_rows: List[Dict] = []
    for capture_device in sorted({str(r.get("capture_device") or "default") for r in all_rows}):
        chunk = [r for r in all_rows if str(r.get("capture_device") or "default") == capture_device]
        device_summary_rows.append(_summary_row(args.label, chunk, capture_device=capture_device))

    ta_rows = [r for r in all_rows if str(r.get("capture_device") or "").lower() == "ta_device"]
    write_csv(out_root / "cross_device_per_query.csv", all_rows)
    write_csv(out_root / "cross_device_summary_by_combo.csv", combo_summary_rows)
    write_csv(out_root / "cross_device_summary_by_device.csv", device_summary_rows)
    write_csv(out_root / "cross_device_ta_only.csv", ta_rows)
    print(f"[INFO] per-query: {out_root / 'cross_device_per_query.csv'}")
    print(f"[INFO] summary by combo: {out_root / 'cross_device_summary_by_combo.csv'}")
    print(f"[INFO] summary by device: {out_root / 'cross_device_summary_by_device.csv'}")
    print(f"[INFO] ta_device subset: {out_root / 'cross_device_ta_only.csv'}")


if __name__ == "__main__":
    main()
