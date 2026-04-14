"""Offline analysis of corridor/building grouping from dataset metadata (e.g. ``corridor_info.yaml``).

Not used by the tests; for sanity checks and statistics by condition."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _safe_float(v: object, default: Optional[float] = None) -> Optional[float]:
    try:
        if v is None:
            return default
        s = str(v).strip()
        if s == "":
            return default
        return float(s)
    except Exception:
        return default


def _norm_path(path: Path) -> str:
    return str(path).replace("\\", "/").lower()


def infer_group(building: str) -> str:
    if building == "JWCentre":
        return "high_ceiling"
    if building == "CMEB2F5":
        return "low_texture_low_ceiling"
    return "normal"


def load_corridor_groups(data_root: Path) -> Dict[Tuple[str, str], str]:
    groups: Dict[Tuple[str, str], str] = {}
    for info_path in sorted(data_root.rglob("Meta/corridor_info.yaml")):
        # Path schema: .../<Building>/<Corridor>/Meta/corridor_info.yaml
        if len(info_path.parents) < 3:
            continue
        building = info_path.parents[2].name
        corridor = info_path.parents[1].name
        group = infer_group(building)
        groups[(building, corridor)] = group
    return groups


def load_gt_map(gt_csv: Path, data_root: Path) -> Dict[str, Dict]:
    mapping: Dict[str, Dict] = {}
    with gt_csv.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = Path(row["query_path"])
            if not q.is_absolute():
                q = data_root / q
            rel = q
            try:
                rel = q.relative_to(data_root)
            except Exception:
                pass
            info = {
                "gt_building": row.get("gt_building", ""),
                "gt_corridor": row.get("gt_corridor", ""),
                "gt_dist_m": _safe_float(row.get("gt_dist_m"), None),
            }
            mapping[_norm_path(q)] = info
            mapping[_norm_path(rel)] = info
    return mapping


def discover_eval_csvs(eval_csvs: List[str], eval_dir: Optional[str]) -> List[Path]:
    if eval_csvs:
        return [Path(p) for p in eval_csvs]
    if not eval_dir:
        raise ValueError("Provide --eval_csv (multiple allowed) or --eval_dir.")
    d = Path(eval_dir)
    out = []
    for p in d.glob("eval_*.csv"):
        name = p.name
        if "_gt_" in name:
            continue
        if name.startswith("eval_group_summary") or name.startswith("eval_per_query_with_group") or name.startswith("eval_failures"):
            continue
        out.append(p)
    return sorted(out)


def combo_name_from_row_or_file(row: Dict, path: Path) -> str:
    extractor = (row.get("extractor") or "").strip()
    matcher = (row.get("matcher") or "").strip()
    if extractor and matcher:
        return f"{extractor}+{matcher}"
    stem = path.stem
    if stem.startswith("eval_"):
        parts = stem.split("_")
        if len(parts) >= 3:
            extractor = parts[1]
            matcher = "_".join(parts[2:])
            return f"{extractor}+{matcher}"
    return "unknown"


def compute_macro_f1_corridor(rows: List[Dict]) -> float:
    labels = sorted({str(r.get("gt_corridor", "")) for r in rows if str(r.get("gt_corridor", ""))})
    if not labels:
        return 0.0
    f1s = []
    for c in labels:
        tp = sum(1 for r in rows if r.get("gt_corridor") == c and r.get("pred_corridor") == c)
        fp = sum(1 for r in rows if r.get("gt_corridor") != c and r.get("pred_corridor") == c)
        fn = sum(1 for r in rows if r.get("gt_corridor") == c and r.get("pred_corridor") != c)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * rc / (p + rc)) if (p + rc) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def summarize_group(rows: List[Dict]) -> Dict:
    n = len(rows)
    if n == 0:
        return {
            "count": 0,
            "acc_building": 0.0,
            "acc_corridor": 0.0,
            "f1_corridor": 0.0,
            "mae": 0.0,
            "total_ms_mean": 0.0,
            "total_ms_median": 0.0,
            "match_ms_mean": 0.0,
            "match_ms_median": 0.0,
        }

    acc_b = sum(1 for r in rows if r.get("pred_building") == r.get("gt_building")) / n
    acc_c = sum(1 for r in rows if r.get("pred_corridor") == r.get("gt_corridor")) / n
    f1_c = compute_macro_f1_corridor(rows)

    errs = [float(r["abs_err_m"]) for r in rows if _safe_float(r.get("abs_err_m"), None) is not None]
    total_ms = [float(r["total_ms"]) for r in rows if _safe_float(r.get("total_ms"), None) is not None]
    match_ms = [float(r["match_ms"]) for r in rows if _safe_float(r.get("match_ms"), None) is not None]

    return {
        "count": n,
        "acc_building": acc_b,
        "acc_corridor": acc_c,
        "f1_corridor": f1_c,
        "mae": float(np.mean(errs)) if errs else 0.0,
        "total_ms_mean": float(np.mean(total_ms)) if total_ms else 0.0,
        "total_ms_median": float(np.median(total_ms)) if total_ms else 0.0,
        "match_ms_mean": float(np.mean(match_ms)) if match_ms else 0.0,
        "match_ms_median": float(np.median(match_ms)) if match_ms else 0.0,
    }


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze localization performance under corridor condition groups.")
    parser.add_argument("--data_root", required=True, help="Dataset root path")
    parser.add_argument("--gt_csv", default="", help="Global GT CSV path (default: <data_root>/global_meta/gt.csv)")
    parser.add_argument("--eval_csv", action="append", default=[], help="Per-query eval CSV path (repeatable)")
    parser.add_argument("--eval_dir", default="", help="Directory containing eval_*.csv")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--topn_fail", type=int, default=5, help="Top-N worst abs_err per group")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    gt_csv = Path(args.gt_csv) if args.gt_csv else (data_root / "global_meta" / "gt.csv")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_root.exists():
        raise FileNotFoundError(f"data_root not found: {data_root}")
    if not gt_csv.exists():
        raise FileNotFoundError(f"gt_csv not found: {gt_csv}")

    eval_paths = discover_eval_csvs(args.eval_csv, args.eval_dir or None)
    if not eval_paths:
        raise FileNotFoundError("No eval CSV files found.")

    groups_map = load_corridor_groups(data_root)
    gt_map = load_gt_map(gt_csv, data_root)

    merged_rows: List[Dict] = []
    for p in eval_paths:
        with p.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                q_raw = row.get("query_path", "")
                q = Path(q_raw) if q_raw else Path("")
                rel = q
                try:
                    rel = q.relative_to(data_root)
                except Exception:
                    pass

                gt = gt_map.get(_norm_path(q), gt_map.get(_norm_path(rel), {}))
                gt_b = row.get("gt_building") or gt.get("gt_building", "")
                gt_c = row.get("gt_corridor") or gt.get("gt_corridor", "")
                gt_d = _safe_float(row.get("gt_dist_m"), gt.get("gt_dist_m"))
                pred_d = _safe_float(row.get("dist_est_m"), None)
                abs_err = _safe_float(row.get("abs_err_m"), None)
                if abs_err is None and gt_d is not None and pred_d is not None:
                    abs_err = abs(pred_d - gt_d)

                group = groups_map.get((str(gt_b), str(gt_c)), infer_group(str(gt_b)))
                combo = combo_name_from_row_or_file(row, p)
                merged_rows.append(
                    {
                        **row,
                        "combo": combo,
                        "group": group,
                        "gt_building": gt_b,
                        "gt_corridor": gt_c,
                        "gt_dist_m": "" if gt_d is None else gt_d,
                        "dist_est_m": "" if pred_d is None else pred_d,
                        "abs_err_m": "" if abs_err is None else abs_err,
                    }
                )

    if not merged_rows:
        raise RuntimeError("No rows loaded from eval CSV.")

    per_query_csv = output_dir / "eval_per_query_with_group.csv"
    write_csv(
        per_query_csv,
        fieldnames=list(merged_rows[0].keys()),
        rows=merged_rows,
    )

    summary_rows: List[Dict] = []
    combos = sorted({r["combo"] for r in merged_rows})
    for combo in combos:
        by_combo = [r for r in merged_rows if r["combo"] == combo]
        for group in ["normal", "high_ceiling", "low_texture_low_ceiling"]:
            chunk = [r for r in by_combo if r["group"] == group]
            s = summarize_group(chunk)
            summary_rows.append(
                {
                    "combo": combo,
                    "group": group,
                    "count": s["count"],
                    "acc_building": s["acc_building"],
                    "acc_corridor": s["acc_corridor"],
                    "f1_corridor": s["f1_corridor"],
                    "mae": s["mae"],
                    "total_ms_mean": s["total_ms_mean"],
                    "total_ms_median": s["total_ms_median"],
                    "match_ms_mean": s["match_ms_mean"],
                    "match_ms_median": s["match_ms_median"],
                }
            )

    group_csv = output_dir / "eval_group_summary.csv"
    write_csv(
        group_csv,
        fieldnames=[
            "combo",
            "group",
            "count",
            "acc_building",
            "acc_corridor",
            "f1_corridor",
            "mae",
            "total_ms_mean",
            "total_ms_median",
            "match_ms_mean",
            "match_ms_median",
        ],
        rows=summary_rows,
    )

    failure_rows: List[Dict] = []
    for combo in combos:
        by_combo = [r for r in merged_rows if r["combo"] == combo]
        for group in ["normal", "high_ceiling", "low_texture_low_ceiling"]:
            chunk = [r for r in by_combo if r["group"] == group]
            with_err = [r for r in chunk if _safe_float(r.get("abs_err_m"), None) is not None]
            with_err = sorted(with_err, key=lambda r: float(r["abs_err_m"]), reverse=True)
            for r in with_err[: max(1, args.topn_fail)]:
                failure_rows.append(
                    {
                        "combo": combo,
                        "group": group,
                        "failure_type": "top_abs_err",
                        "query_path": r.get("query_path", ""),
                        "gt_building": r.get("gt_building", ""),
                        "gt_corridor": r.get("gt_corridor", ""),
                        "pred_building": r.get("pred_building", ""),
                        "pred_corridor": r.get("pred_corridor", ""),
                        "gt_dist_m": r.get("gt_dist_m", ""),
                        "dist_est_m": r.get("dist_est_m", ""),
                        "abs_err_m": r.get("abs_err_m", ""),
                        "best_ref_filename": r.get("best_ref_filename", ""),
                        "best_inliers": r.get("best_inliers", ""),
                        "best_avg_conf": r.get("best_avg_conf", ""),
                    }
                )
            wrong = [r for r in chunk if str(r.get("pred_corridor", "")) != str(r.get("gt_corridor", ""))]
            for r in wrong:
                failure_rows.append(
                    {
                        "combo": combo,
                        "group": group,
                        "failure_type": "corridor_mismatch",
                        "query_path": r.get("query_path", ""),
                        "gt_building": r.get("gt_building", ""),
                        "gt_corridor": r.get("gt_corridor", ""),
                        "pred_building": r.get("pred_building", ""),
                        "pred_corridor": r.get("pred_corridor", ""),
                        "gt_dist_m": r.get("gt_dist_m", ""),
                        "dist_est_m": r.get("dist_est_m", ""),
                        "abs_err_m": r.get("abs_err_m", ""),
                        "best_ref_filename": r.get("best_ref_filename", ""),
                        "best_inliers": r.get("best_inliers", ""),
                        "best_avg_conf": r.get("best_avg_conf", ""),
                    }
                )

    fail_csv = output_dir / "eval_failures.csv"
    write_csv(
        fail_csv,
        fieldnames=[
            "combo",
            "group",
            "failure_type",
            "query_path",
            "gt_building",
            "gt_corridor",
            "pred_building",
            "pred_corridor",
            "gt_dist_m",
            "dist_est_m",
            "abs_err_m",
            "best_ref_filename",
            "best_inliers",
            "best_avg_conf",
        ],
        rows=failure_rows,
    )

    print(f"[INFO] per-query with group: {per_query_csv}")
    print(f"[INFO] group summary: {group_csv}")
    print(f"[INFO] failures: {fail_csv}")


if __name__ == "__main__":
    main()
