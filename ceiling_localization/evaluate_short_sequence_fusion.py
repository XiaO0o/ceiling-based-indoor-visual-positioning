from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from evaluation_utils import (
    confidence_weight,
    group_sequence_rows,
    linear_interp_distance,
    majority_vote_scene,
    parse_combinations,
    read_csv_rows,
    resolve_sequence_frames,
    sequence_center_distance,
    write_csv,
)


def _robust_conf_weighted_distance(rows: List[Dict]) -> float | None:
    valid = [r for r in rows if r.get("dist_est_m") is not None]
    if not valid:
        return None
    d = np.array([float(r["dist_est_m"]) for r in valid], dtype=np.float32)
    w = confidence_weight(valid).astype(np.float32)
    if d.size >= 3:
        center = float(np.sum(w * d) / max(np.sum(w), 1e-6))
        dev = np.abs(d - center)
        mad = float(np.median(dev))
        scale = max(0.35, 1.4826 * mad)
        robust = 1.0 / (1.0 + np.square(dev / max(scale, 1e-6)))
        w = w * (0.25 + robust)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return float(np.median(d))
    return float(np.sum(w * d) / w_sum)


def _fuse_distance(rows: List[Dict], method: str) -> float | None:
    valid = [r for r in rows if r.get("dist_est_m") is not None]
    if not valid:
        return None
    d = np.array([float(r["dist_est_m"]) for r in valid], dtype=np.float32)
    if method == "mean":
        return float(np.mean(d))
    if method == "median":
        return float(np.median(d))
    if method == "conf_weighted":
        w = confidence_weight(valid)
        return float(np.sum(w * d) / max(np.sum(w), 1e-6))
    if method == "robust_conf_weighted":
        return _robust_conf_weighted_distance(valid)
    raise ValueError(f"Unsupported fusion method: {method}")


def _abs_err(pred: float | None, gt: float | None) -> float | None:
    if pred is None or gt is None:
        return None
    return abs(float(pred) - float(gt))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ceiling Localization Experiment C: Seq5 short-sequence evaluation.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--feature_root", required=True, help="Base feature root")
    parser.add_argument("--output_root", required=True, help="Suggested: results/short_sequence_fusion")
    parser.add_argument("--sequence_meta_csv", default="", help="Default: <data_root>/global_meta/all_sequence_meta.csv")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--method", choices=["nearest", "weighted"], default="weighted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--combos", default="")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    feature_root = Path(args.feature_root)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    seq_csv = (
        Path(args.sequence_meta_csv)
        if args.sequence_meta_csv
        else data_root / "global_meta" / "all_sequence_meta.csv"
    )
    combos = parse_combinations(args.combos)
    try:
        from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing runtime dependency for localization (likely torch). "
            "Please install requirements in your ceiling localization environment."
        ) from exc

    seq_rows = read_csv_rows(seq_csv)
    groups = group_sequence_rows(seq_rows)
    seq5_keys = [k for k in groups.keys() if k[3] == "seq5"]
    if not seq5_keys:
        raise RuntimeError(f"No seq5 sequences found in {seq_csv}")

    frame_rows_out: List[Dict] = []
    sequence_rows_out: List[Dict] = []
    compare_rows_out: List[Dict] = []

    fusion_methods = ["mean", "median", "conf_weighted", "robust_conf_weighted"]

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

        for key in sorted(seq5_keys):
            building, corridor, sequence_id, sequence_type = key
            meta_rows = groups[key]
            frames = resolve_sequence_frames(data_root, building, corridor, sequence_id, meta_rows)
            if not frames:
                continue

            start_m = meta_rows[0].get("start_m")
            end_m = meta_rows[0].get("end_m")
            start_v = float(start_m) if start_m not in ("", None) else None
            end_v = float(end_m) if end_m not in ("", None) else None
            center_m = sequence_center_distance(start_v, end_v)

            seq_frame_rows: List[Dict] = []
            for i, frame in enumerate(frames, start=1):
                pred = engine.localize_path(Path(frame["frame_path"]))
                gt_interp = linear_interp_distance(i, len(frames), start_v, end_v)
                row = {
                    "combo": combo.name,
                    "extractor": combo.extractor,
                    "matcher": combo.matcher,
                    "building": building,
                    "corridor": corridor,
                    "sequence_id": sequence_id,
                    "sequence_type": sequence_type,
                    "frame_index": frame.get("frame_index", i),
                    "frame_name": frame.get("frame_name", Path(frame["frame_path"]).name),
                    "frame_path": str(frame["frame_path"]),
                    "gt_seq_start_m": start_v,
                    "gt_seq_end_m": end_v,
                    "gt_seq_center_m": center_m,
                    "gt_interp_m": gt_interp,
                    "pred_building": pred.get("pred_building", ""),
                    "pred_corridor": pred.get("pred_corridor", ""),
                    "dist_est_m": pred.get("dist_est_m"),
                    "abs_err_to_center_m": _abs_err(pred.get("dist_est_m"), center_m),
                    "abs_err_to_interp_m": _abs_err(pred.get("dist_est_m"), gt_interp),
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
                seq_frame_rows.append(row)
                frame_rows_out.append(row)

            valid_rows = [r for r in seq_frame_rows if r["success"] == 1 and r["dist_est_m"] is not None]
            scene_source = valid_rows if valid_rows else seq_frame_rows
            pred_b, pred_c = majority_vote_scene(scene_source)

            single_errs = [r["abs_err_to_center_m"] for r in seq_frame_rows if r["abs_err_to_center_m"] is not None]
            single_corridor_acc = (
                float(np.mean([int(r["pred_corridor"] == corridor) for r in seq_frame_rows])) if seq_frame_rows else 0.0
            )

            compare_row = {
                "combo": combo.name,
                "extractor": combo.extractor,
                "matcher": combo.matcher,
                "building": building,
                "corridor": corridor,
                "sequence_id": sequence_id,
                "n_frames": len(seq_frame_rows),
                "gt_seq_start_m": start_v,
                "gt_seq_end_m": end_v,
                "gt_seq_center_m": center_m,
                "single_mean_abs_err_to_center_m": float(np.mean(single_errs)) if single_errs else None,
                "single_median_abs_err_to_center_m": float(np.median(single_errs)) if single_errs else None,
                "single_best_abs_err_to_center_m": float(np.min(single_errs)) if single_errs else None,
                "single_corridor_acc": single_corridor_acc,
            }

            for fm in fusion_methods:
                dist_fused = _fuse_distance(valid_rows if valid_rows else seq_frame_rows, fm)
                abs_fused = _abs_err(dist_fused, center_m)
                seq_row = {
                    "combo": combo.name,
                    "extractor": combo.extractor,
                    "matcher": combo.matcher,
                    "building": building,
                    "corridor": corridor,
                    "sequence_id": sequence_id,
                    "sequence_type": sequence_type,
                    "fusion_method": fm,
                    "n_frames": len(seq_frame_rows),
                    "gt_seq_start_m": start_v,
                    "gt_seq_end_m": end_v,
                    "gt_seq_center_m": center_m,
                    "pred_building": pred_b,
                    "pred_corridor": pred_c,
                    "fused_dist_est_m": dist_fused,
                    "fused_abs_err_to_center_m": abs_fused,
                    "corridor_correct": int(pred_c == corridor),
                    "building_correct": int(pred_b == building),
                    "method": args.method,
                }
                sequence_rows_out.append(seq_row)
                compare_row[f"{fm}_fused_dist_est_m"] = dist_fused
                compare_row[f"{fm}_fused_abs_err_to_center_m"] = abs_fused
                compare_row[f"{fm}_corridor_correct"] = int(pred_c == corridor)

            compare_rows_out.append(compare_row)

    write_csv(out_root / "seq5_per_frame.csv", frame_rows_out)
    write_csv(out_root / "seq5_per_sequence_fusion.csv", sequence_rows_out)
    write_csv(out_root / "seq5_single_vs_fusion.csv", compare_rows_out)
    print(f"[INFO] per-frame: {out_root / 'seq5_per_frame.csv'}")
    print(f"[INFO] per-sequence fusion: {out_root / 'seq5_per_sequence_fusion.csv'}")
    print(f"[INFO] compare: {out_root / 'seq5_single_vs_fusion.csv'}")


if __name__ == "__main__":
    main()
