from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

from evaluation_utils import parse_combinations, read_csv_rows, safe_float, summarize_eval_rows, write_csv
from quality_aware_hierarchical_fusion import QualityAwareHierarchicalFusion


STANDARD_SCENES = {
    ("CMEB2F5", "C1"),
    ("EMBuilding", "C1"),
    ("EMBuilding", "C2"),
    ("JNBuilding", "C1"),
    ("JWCentre", "C1"),
    ("WABuilding", "C1"),
}


TEST_IMG_RE = re.compile(r"^[A-Za-z0-9]+_C\d+_test_\d+\.jpe?g$", re.IGNORECASE)


def _resolve_query_path(data_root: Path, row: Dict[str, str]) -> Path:
    query_path = str(row.get("query_path") or "").strip()
    if query_path:
        p = Path(query_path)
        return p if p.is_absolute() else (data_root / p)
    building = str(row.get("building") or "").strip()
    corridor = str(row.get("corridor_id") or row.get("corridor") or "").strip()
    image_name = str(row.get("image_name") or row.get("query_image") or "").strip()
    return data_root / building / corridor / "Test" / image_name


def _is_standard_single_test(row: Dict[str, str]) -> bool:
    building = str(row.get("building") or "").strip()
    corridor = str(row.get("corridor_id") or row.get("corridor") or "").strip()
    image_name = str(row.get("image_name") or row.get("query_image") or "").strip()
    capture_device = str(row.get("capture_device") or "").strip().lower()
    if (building, corridor) not in STANDARD_SCENES:
        return False
    if capture_device == "ta_device":
        return False
    name_low = image_name.lower()
    if "_test_ta_" in name_low:
        return False
    if "_hl_" in name_low or "_hm_" in name_low or "_hh_" in name_low:
        return False
    if "seq5" in name_low or "pf_" in name_low:
        return False
    if not TEST_IMG_RE.match(image_name):
        return False
    return True


def _compute_topk_scene_hit(topk_report: List[Dict], gt_building: str, gt_corridor: str) -> int:
    for candidate in topk_report:
        if str(candidate.get("building", "")) == gt_building and str(candidate.get("corridor", "")) == gt_corridor:
            return 1
    return 0


def _avg(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _summary_row(label: str, rows: List[Dict], group_name: str = "", group_value: str = "") -> Dict:
    summary = summarize_eval_rows(rows)
    inliers = [float(r.get("best_inliers", 0.0)) for r in rows]
    confs = [float(r.get("best_avg_conf", 0.0)) for r in rows]
    sims = [float(r.get("best_similarity", 0.0)) for r in rows]
    topk_hits = [int(r.get("topk_scene_hit", 0)) for r in rows]
    used_models = [float(r.get("used_models", 0.0)) for r in rows]
    fusion_confs = [float(r.get("fusion_confidence", 0.0)) for r in rows]
    scene_consensus = [float(r.get("scene_consensus", 0.0)) for r in rows]
    clip_delta = [float(r.get("clip_delta_m", 0.0)) for r in rows]
    return {
        "combo": label,
        "group_name": group_name,
        "group_value": group_value,
        "count": summary["count"],
        "accuracy_building": summary["acc_building"],
        "accuracy_corridor": summary["acc_corridor"],
        "precision_corridor": summary["precision_corridor"],
        "recall_corridor": summary["recall_corridor"],
        "f1_score_corridor": summary["f1_corridor"],
        "mean_abs_error_m": summary["mae"],
        "median_abs_error_m": summary["medae"],
        "processing_latency_ms_mean": summary["total_ms_mean"],
        "processing_latency_ms_median": summary["total_ms_median"],
        "match_latency_ms_mean": summary["match_ms_mean"],
        "match_latency_ms_median": summary["match_ms_median"],
        "topk_scene_hit_rate": _avg([float(v) for v in topk_hits]),
        "avg_inliers": _avg(inliers),
        "avg_confidence": _avg(confs),
        "avg_score": _avg(sims),
        "avg_used_models": _avg(used_models),
        "avg_fusion_confidence": _avg(fusion_confs),
        "avg_scene_consensus": _avg(scene_consensus),
        "avg_clip_delta_m": _avg(clip_delta),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standard single-image Stage2 ensemble evaluation."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--feature_root", required=True, help="Base feature root containing extractor folders")
    parser.add_argument("--output_root", required=True, help="Suggested: results/standard_single_frame_qahf")
    parser.add_argument("--test_gt_csv", default="", help="Default: <data_root>/global_meta/all_test_gt.csv")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--method", choices=["nearest", "weighted"], default="weighted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--combos",
        default="",
        help="Comma-separated combos, default runs the 4 standard combinations.",
    )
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
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    test_gt_csv = (
        Path(args.test_gt_csv)
        if args.test_gt_csv
        else (data_root / "global_meta" / "all_test_gt.csv")
    )
    gt_rows = read_csv_rows(test_gt_csv)
    target_rows = [row for row in gt_rows if _is_standard_single_test(row)]
    if not target_rows:
        raise RuntimeError(
            f"No rows selected from standard single-image test set. CSV={test_gt_csv}"
        )

    combos = parse_combinations(args.combos)
    runner = QualityAwareHierarchicalFusion(
        data_root=data_root,
        feature_root=feature_root,
        combos=combos,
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

    per_query_rows: List[Dict] = []
    for row in target_rows:
        building = str(row.get("building") or "").strip()
        corridor = str(row.get("corridor_id") or row.get("corridor") or "").strip()
        query_image = str(row.get("image_name") or "").strip()
        gt_distance = safe_float(row.get("gt_distance_m"))
        query_path = _resolve_query_path(data_root, row)

        pred = runner.localize_path(query_path, topk_report_n=max(5, args.topk))
        pred_distance = safe_float(pred.get("dist_est_m"))
        abs_err = None
        if pred_distance is not None and gt_distance is not None:
            abs_err = abs(float(pred_distance) - float(gt_distance))

        topk_report = pred.get("topk_report", [])
        topk_scene_hit = _compute_topk_scene_hit(
            topk_report=topk_report if isinstance(topk_report, list) else [],
            gt_building=building,
            gt_corridor=corridor,
        )

        per_query_rows.append(
            {
                "query_image": query_image,
                "query_path": str(query_path),
                "combo": args.label,
                "method": args.method,
                "gt_building": building,
                "gt_corridor": corridor,
                "gt_distance_m": gt_distance,
                "pred_building": pred.get("pred_building", ""),
                "pred_corridor": pred.get("pred_corridor", ""),
                "pred_distance_m": pred_distance,
                "abs_error_m": abs_err,
                "abs_err_m": abs_err,
                "correct_building": int(pred.get("pred_building", "") == building),
                "correct_corridor": int(pred.get("pred_corridor", "") == corridor),
                "topk_scene_hit": int(topk_scene_hit),
                "best_ref_filename": pred.get("best_ref_filename", ""),
                "best_inliers": pred.get("best_inliers", 0),
                "best_avg_confidence": pred.get("best_avg_conf", 0.0),
                "best_avg_conf": pred.get("best_avg_conf", 0.0),
                "best_score": pred.get("best_similarity", 0.0),
                "best_similarity": pred.get("best_similarity", 0.0),
                "feature_latency_ms": pred.get("feature_ms", 0.0),
                "retrieval_latency_ms": pred.get("retrieval_ms", 0.0),
                "match_latency_ms": pred.get("match_ms", 0.0),
                "match_ms": pred.get("match_ms", 0.0),
                "processing_latency_ms": pred.get("total_ms", 0.0),
                "total_ms": pred.get("total_ms", 0.0),
                "success": int(bool(pred.get("success", False))),
                "error": pred.get("error", ""),
                "used_models": pred.get("used_models", 0),
                "fusion_confidence": pred.get("confidence", 0.0),
                "scene_consensus": pred.get("scene_consensus", 0.0),
                "clip_delta_m": pred.get("clip_delta_m", 0.0),
            }
        )

    summary_rows = [_summary_row(args.label, per_query_rows)]
    corridor_summary_rows: List[Dict] = []
    corridors = sorted({str(row.get("gt_corridor") or "") for row in per_query_rows})
    for corridor in corridors:
        chunk = [row for row in per_query_rows if str(row.get("gt_corridor") or "") == corridor]
        corridor_summary_rows.append(
            _summary_row(args.label, chunk, group_name="corridor", group_value=corridor)
        )

    per_query_path = output_root / f"per_query_{args.label}.csv"
    summary_path = output_root / f"summary_{args.label}.csv"
    corridor_summary_path = output_root / f"summary_{args.label}_corridor.csv"
    write_csv(per_query_path, per_query_rows)
    write_csv(summary_path, summary_rows)
    write_csv(corridor_summary_path, corridor_summary_rows)

    print(f"[INFO] scene bounds sources: {runner.scene_bound_sources}")
    print(f"[INFO] per-query: {per_query_path}")
    print(f"[INFO] summary: {summary_path}")
    print(f"[INFO] corridor summary: {corridor_summary_path}")


if __name__ == "__main__":
    main()
