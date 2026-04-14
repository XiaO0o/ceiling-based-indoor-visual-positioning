from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from evaluation_utils import parse_combinations, read_csv_rows, safe_float, summarize_eval_rows, write_csv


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
    for c in topk_report:
        if str(c.get("building", "")) == gt_building and str(c.get("corridor", "")) == gt_corridor:
            return 1
    return 0


def _avg(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _summary_row(combo: str, rows: List[Dict], group_name: str = "", group_value: str = "") -> Dict:
    s = summarize_eval_rows(rows)
    inliers = [float(r.get("best_inliers", 0.0)) for r in rows]
    confs = [
        float(r.get("best_avg_conf", r.get("best_avg_confidence", 0.0)))
        for r in rows
    ]
    sims = [float(r.get("best_similarity", r.get("best_score", 0.0))) for r in rows]
    topk_hits = [int(r.get("topk_scene_hit", 0)) for r in rows]
    return {
        "combo": combo,
        "group_name": group_name,
        "group_value": group_value,
        "count": s["count"],
        "accuracy_building": s["acc_building"],
        "accuracy_corridor": s["acc_corridor"],
        "precision_corridor": s["precision_corridor"],
        "recall_corridor": s["recall_corridor"],
        "f1_score_corridor": s["f1_corridor"],
        "mean_abs_error_m": s["mae"],
        "median_abs_error_m": s["medae"],
        "processing_latency_ms_mean": s["total_ms_mean"],
        "processing_latency_ms_median": s["total_ms_median"],
        "match_latency_ms_mean": s["match_ms_mean"],
        "match_latency_ms_median": s["match_ms_median"],
        "topk_scene_hit_rate": _avg([float(v) for v in topk_hits]),
        "avg_inliers": _avg(inliers),
        "avg_confidence": _avg(confs),
        "avg_score": _avg(sims),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standard single-image test set evaluation."
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--feature_root", required=True, help="Base feature root containing extractor folders")
    parser.add_argument("--output_root", required=True, help="Suggested: results/standard_single_frame")
    parser.add_argument("--test_gt_csv", default="", help="Default: <data_root>/global_meta/all_test_gt.csv")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--method", choices=["nearest", "weighted"], default="weighted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--combos",
        default="",
        help="Comma-separated combos, default runs 4 required combinations.",
    )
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
    target_rows = [r for r in gt_rows if _is_standard_single_test(r)]
    if not target_rows:
        raise RuntimeError(
            f"No rows selected from standard single-image test set. CSV={test_gt_csv}"
        )

    combos = parse_combinations(args.combos)
    try:
        from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing runtime dependency for localization (likely torch). "
            "Please install requirements in your ceiling localization environment."
        ) from exc

    all_per_query: List[Dict] = []
    summary_by_combo: List[Dict] = []
    summary_by_combo_corridor: List[Dict] = []

    for combo in combos:
        try:
            engine = SingleFrameLocalizer(
                data_root=data_root,
                feature_root=feature_root / combo.extractor,
                extractor_name=combo.extractor,
                matcher_name=combo.matcher,
                device=args.device,
                topk=args.topk,
                method=args.method,
            )
        except Exception as exc:
            print(f"[SKIP] {combo.name}: {exc}")
            continue

        combo_rows: List[Dict] = []
        for row in target_rows:
            building = str(row.get("building") or "").strip()
            corridor = str(row.get("corridor_id") or row.get("corridor") or "").strip()
            query_image = str(row.get("image_name") or "").strip()
            gt_distance = safe_float(row.get("gt_distance_m"))
            query_path = _resolve_query_path(data_root, row)

            pred = engine.localize_path(query_path)
            pred_distance = safe_float(pred.get("dist_est_m"))
            abs_err = None
            if pred_distance is not None and gt_distance is not None:
                abs_err = abs(pred_distance - gt_distance)

            topk_report = pred.get("topk_report", [])
            topk_scene_hit = _compute_topk_scene_hit(
                topk_report=topk_report if isinstance(topk_report, list) else [],
                gt_building=building,
                gt_corridor=corridor,
            )

            out = {
                "query_image": query_image,
                "query_path": str(query_path),
                "combo": combo.name,
                "extractor": combo.extractor,
                "matcher": combo.matcher,
                "method": args.method,
                "gt_building": building,
                "gt_corridor": corridor,
                "gt_distance_m": gt_distance,
                "pred_building": pred.get("pred_building", ""),
                "pred_corridor": pred.get("pred_corridor", ""),
                "pred_distance_m": pred_distance,
                "abs_error_m": abs_err,
                # Canonical keys consumed by summarize_eval_rows.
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
            }
            combo_rows.append(out)
            all_per_query.append(out)

        write_csv(output_root / f"per_query_{combo.extractor}_{combo.matcher}.csv", combo_rows)
        summary_by_combo.append(_summary_row(combo=combo.name, rows=combo_rows))

        corridors = sorted({str(r.get("gt_corridor") or "") for r in combo_rows})
        for c in corridors:
            chunk = [r for r in combo_rows if str(r.get("gt_corridor") or "") == c]
            summary_by_combo_corridor.append(
                _summary_row(combo=combo.name, rows=chunk, group_name="corridor", group_value=c)
            )

    write_csv(output_root / "per_query_all.csv", all_per_query)
    write_csv(output_root / "summary_by_combo.csv", summary_by_combo)
    write_csv(output_root / "summary_by_combo_corridor.csv", summary_by_combo_corridor)
    print(f"[INFO] per-query(all): {output_root / 'per_query_all.csv'}")
    print(f"[INFO] summary(combo): {output_root / 'summary_by_combo.csv'}")
    print(f"[INFO] summary(combo+corridor): {output_root / 'summary_by_combo_corridor.csv'}")


if __name__ == "__main__":
    main()
