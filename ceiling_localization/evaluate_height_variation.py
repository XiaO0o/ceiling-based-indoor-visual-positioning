from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from evaluation_utils import (
    parse_combinations,
    read_csv_rows,
    safe_float,
    summarize_eval_rows,
    write_csv,
)


def _resolve_query(data_root: Path, row: Dict[str, str]) -> Path:
    q = str(row.get("query_path") or "").strip()
    if q:
        p = Path(q)
        return p if p.is_absolute() else (data_root / p)
    building = str(row.get("building") or "").strip()
    corridor = str(row.get("corridor_id") or row.get("corridor") or "").strip()
    image_name = str(row.get("image_name") or row.get("query_image") or "").strip()
    return data_root / building / corridor / "Test" / image_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Ceiling Localization Experiment A: height robustness evaluation.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--feature_root", required=True, help="Base feature root containing extractor folders")
    parser.add_argument("--output_root", required=True, help="Suggested: results/height_variation")
    parser.add_argument("--height_gt_csv", default="", help="Default: <data_root>/global_meta/all_height_test_gt.csv")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--method", choices=["nearest", "weighted"], default="weighted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--combos",
        default="",
        help="Comma-separated combos. Default runs superpoint+lightglue,aliked+lightglue,disk+lightglue,orb+classic",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    feature_root = Path(args.feature_root)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    gt_csv = Path(args.height_gt_csv) if args.height_gt_csv else (data_root / "global_meta" / "all_height_test_gt.csv")
    combos = parse_combinations(args.combos)
    try:
        from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing runtime dependency for localization (likely torch). "
            "Please install requirements in your ceiling localization environment."
        ) from exc

    gt_rows = read_csv_rows(gt_csv)
    all_rows: List[Dict] = []
    combo_summary_rows: List[Dict] = []
    level_summary_rows: List[Dict] = []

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
        for row in gt_rows:
            query_path = _resolve_query(data_root, row)
            gt_building = str(row.get("building") or "").strip()
            gt_corridor = str(row.get("corridor_id") or row.get("corridor") or "").strip()
            gt_dist = safe_float(row.get("gt_distance_m"))
            height_level = str(row.get("height_level") or "").strip()
            pred = engine.localize_path(query_path)

            dist_est = pred.get("dist_est_m")
            abs_err = None
            if dist_est is not None and gt_dist is not None:
                abs_err = abs(float(dist_est) - float(gt_dist))

            out = {
                "combo": combo.name,
                "extractor": combo.extractor,
                "matcher": combo.matcher,
                "query_image": str(row.get("image_name") or ""),
                "query_path": str(query_path),
                "height_level": height_level,
                "point_index": row.get("point_index", ""),
                "capture_device": str(row.get("capture_device") or ""),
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
            }
            combo_rows.append(out)
            all_rows.append(out)

        combo_stats = summarize_eval_rows(combo_rows)
        combo_summary_rows.append({"combo": combo.name, **combo_stats})

        levels = sorted({str(r.get("height_level") or "") for r in combo_rows})
        for level in levels:
            chunk = [r for r in combo_rows if str(r.get("height_level") or "") == level]
            s = summarize_eval_rows(chunk)
            level_summary_rows.append(
                {
                    "combo": combo.name,
                    "height_level": level,
                    **s,
                }
            )

    write_csv(out_root / "height_per_query.csv", all_rows)
    write_csv(out_root / "height_summary_by_combo.csv", combo_summary_rows)
    write_csv(out_root / "height_summary_by_level.csv", level_summary_rows)
    print(f"[INFO] per-query: {out_root / 'height_per_query.csv'}")
    print(f"[INFO] by combo: {out_root / 'height_summary_by_combo.csv'}")
    print(f"[INFO] by height level: {out_root / 'height_summary_by_level.csv'}")


if __name__ == "__main__":
    main()
