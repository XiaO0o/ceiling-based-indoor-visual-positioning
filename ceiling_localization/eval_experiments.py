"""Supplementary evaluator: arbitrary queries from a GT CSV via ``SingleFrameLocalizer``.

To reproduce the reported results, prefer the protocol-specific ``evaluate_*.py`` scripts
(standard single-frame, cross-device, height variation, Seq5, temporal), which fix the
splits and the output layout."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from evaluation_utils import (
    Combo,
    parse_combinations,
    read_csv_rows,
    safe_float,
    summarize_eval_rows,
    write_csv,
)


def _resolve_gt_row(data_root: Path, row: Dict[str, str]) -> Dict:
    query_path_raw = str(row.get("query_path", "")).strip()
    if query_path_raw:
        query_path = Path(query_path_raw)
        if not query_path.is_absolute():
            query_path = data_root / query_path
    else:
        image_name = (
            str(row.get("query_image") or row.get("image_name") or row.get("filename") or "").strip()
        )
        building = str(row.get("gt_building") or row.get("building") or "").strip()
        corridor = str(row.get("gt_corridor") or row.get("corridor_id") or row.get("corridor") or "").strip()
        query_path = data_root / building / corridor / "Test" / image_name

    gt_building = str(row.get("gt_building") or row.get("building") or "").strip()
    gt_corridor = str(row.get("gt_corridor") or row.get("corridor_id") or row.get("corridor") or "").strip()
    gt_dist_m = safe_float(row.get("gt_dist_m"))
    if gt_dist_m is None:
        gt_dist_m = safe_float(row.get("gt_distance_m"))

    return {
        "query_path": query_path,
        "query_image": str(row.get("query_image") or row.get("image_name") or query_path.name),
        "gt_building": gt_building,
        "gt_corridor": gt_corridor,
        "gt_dist_m": gt_dist_m,
        "query_type": str(row.get("query_type") or row.get("split") or "").strip(),
        "capture_device": str(row.get("capture_device") or "").strip(),
        "height_level": str(row.get("height_level") or "").strip(),
    }


def parse_gt_csv(gt_csv: Path, data_root: Path) -> List[Dict]:
    rows = read_csv_rows(gt_csv)
    return [_resolve_gt_row(data_root, r) for r in rows]


def _eval_combo(
    data_root: Path,
    base_feature_root: Path,
    gt_rows: List[Dict],
    combo: Combo,
    topk: int,
    method: str,
    device: str,
) -> List[Dict]:
    from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel

    engine = SingleFrameLocalizer(
        data_root=data_root,
        feature_root=base_feature_root / combo.extractor,
        extractor_name=combo.extractor,
        matcher_name=combo.matcher,
        device=device,
        topk=topk,
        method=method,
    )

    out: List[Dict] = []
    for row in gt_rows:
        pred = engine.localize_path(Path(row["query_path"]))
        dist_est = pred.get("dist_est_m")
        gt_dist = row.get("gt_dist_m")
        abs_err = None
        if dist_est is not None and gt_dist is not None:
            abs_err = abs(float(dist_est) - float(gt_dist))

        out.append(
            {
                "combo": combo.name,
                "extractor": combo.extractor,
                "matcher": combo.matcher,
                "query_path": str(row["query_path"]),
                "query_image": row["query_image"],
                "query_type": row["query_type"],
                "capture_device": row["capture_device"],
                "height_level": row["height_level"],
                "gt_building": row["gt_building"],
                "gt_corridor": row["gt_corridor"],
                "gt_dist_m": row["gt_dist_m"],
                "pred_building": pred.get("pred_building", ""),
                "pred_corridor": pred.get("pred_corridor", ""),
                "dist_est_m": dist_est,
                "abs_err_m": abs_err,
                "correct_building": int(pred.get("pred_building", "") == row["gt_building"]),
                "correct_corridor": int(pred.get("pred_corridor", "") == row["gt_corridor"]),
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
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate extractor/matcher combinations (Ceiling Localization compatible).")
    parser.add_argument("--data_root", required=True, help="Dataset root path")
    parser.add_argument("--feature_root", required=True, help="Base feature root path")
    parser.add_argument("--gt_csv", required=True, help="GT CSV path")
    parser.add_argument("--output_dir", required=True, help="Output directory for CSV results")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--method", choices=["nearest", "weighted"], default="weighted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--combos",
        default="",
        help="Comma-separated combos, e.g. superpoint+lightglue,aliked+lightglue,disk+lightglue,orb+classic",
    )
    args = parser.parse_args()

    np.random.seed(0)
    data_root = Path(args.data_root)
    base_feature_root = Path(args.feature_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_rows = parse_gt_csv(Path(args.gt_csv), data_root)
    combos = parse_combinations(args.combos)
    try:
        from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing runtime dependency for localization (likely torch). "
            "Please install requirements in your ceiling localization environment."
        ) from exc

    all_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    for combo in combos:
        feature_root = base_feature_root / combo.extractor
        if not (feature_root / "ref_meta.csv").exists():
            print(f"[SKIP] Missing features for {combo.name}: {(feature_root / 'ref_meta.csv')}")
            continue
        try:
            combo_rows = _eval_combo(
                data_root=data_root,
                base_feature_root=base_feature_root,
                gt_rows=gt_rows,
                combo=combo,
                topk=args.topk,
                method=args.method,
                device=args.device,
            )
        except Exception as exc:
            print(f"[SKIP] {combo.name} failed: {exc}")
            continue

        all_rows.extend(combo_rows)
        per_csv = output_dir / f"eval_{combo.extractor}_{combo.matcher}.csv"
        write_csv(per_csv, combo_rows)

        s = summarize_eval_rows(combo_rows)
        summary_rows.append(
            {
                "combo": combo.name,
                **s,
            }
        )
        print(
            f"[{combo.name}] "
            f"Acc(B): {s['acc_building']:.3f}, Acc(C): {s['acc_corridor']:.3f}, "
            f"P(C): {s['precision_corridor']:.3f}, R(C): {s['recall_corridor']:.3f}, "
            f"F1(C): {s['f1_corridor']:.3f}, MAE(all): {s['mae']:.3f}, "
            f"Total(ms,mean): {s['total_ms_mean']:.1f}"
        )

    if all_rows:
        write_csv(output_dir / "eval_all_per_query.csv", all_rows)
    if summary_rows:
        write_csv(output_dir / "summary.csv", summary_rows)


if __name__ == "__main__":
    main()
