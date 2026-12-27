from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from evaluation_utils import (
    Combo,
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


def _fuse_dist(rows: List[Dict], method: str) -> float | None:
    vals = [float(r["dist_est_m"]) for r in rows if r.get("dist_est_m") is not None]
    if not vals:
        return None
    arr = np.array(vals, dtype=np.float32)
    if method == "mean":
        return float(np.mean(arr))
    if method == "median":
        return float(np.median(arr))
    if method == "conf_weighted":
        w_rows = [r for r in rows if r.get("dist_est_m") is not None]
        w = confidence_weight(w_rows)
        d = np.array([float(r["dist_est_m"]) for r in w_rows], dtype=np.float32)
        return float(np.sum(w * d) / max(np.sum(w), 1e-6))
    raise ValueError(f"Unknown fusion method: {method}")


def _run_one_sequence(
    data_root: Path,
    sequence_rows: List[Dict],
    combo: Combo,
    feature_root_base: Path,
    device: str,
    topk: int,
    method: str,
    fusion: str,
) -> tuple[List[Dict], Dict]:
    building = str(sequence_rows[0].get("building") or "").strip()
    corridor = str(sequence_rows[0].get("corridor_id") or sequence_rows[0].get("corridor") or "").strip()
    sequence_id = str(sequence_rows[0].get("sequence_id") or sequence_rows[0].get("seq_id") or "").strip()
    start_m = sequence_rows[0].get("start_m")
    end_m = sequence_rows[0].get("end_m")
    center_m = sequence_center_distance(
        float(start_m) if start_m not in ("", None) else None,
        float(end_m) if end_m not in ("", None) else None,
    )

    frames = resolve_sequence_frames(data_root, building, corridor, sequence_id, sequence_rows)
    if not frames:
        raise RuntimeError(f"No frames resolved for {building}/{corridor}/{sequence_id}")

    from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel

    engine = SingleFrameLocalizer(
        data_root=data_root,
        feature_root=feature_root_base / combo.extractor,
        extractor_name=combo.extractor,
        matcher_name=combo.matcher,
        device=device,
        topk=topk,
        method=method,
    )

    frame_rows: List[Dict] = []
    for i, frame in enumerate(frames, start=1):
        pred = engine.localize_path(Path(frame["frame_path"]))
        gt_interp = linear_interp_distance(
            frame_idx_1based=i,
            n_frames=len(frames),
            start_m=float(start_m) if start_m not in ("", None) else None,
            end_m=float(end_m) if end_m not in ("", None) else None,
        )
        abs_err_center = None
        if center_m is not None and pred.get("dist_est_m") is not None:
            abs_err_center = abs(float(pred["dist_est_m"]) - float(center_m))
        frame_rows.append(
            {
                "combo": combo.name,
                "extractor": combo.extractor,
                "matcher": combo.matcher,
                "building": building,
                "corridor": corridor,
                "sequence_id": sequence_id,
                "frame_index": frame.get("frame_index", i),
                "frame_name": frame.get("frame_name", Path(frame["frame_path"]).name),
                "frame_path": str(frame["frame_path"]),
                "gt_seq_start_m": start_m,
                "gt_seq_end_m": end_m,
                "gt_seq_center_m": center_m,
                "gt_interp_m": gt_interp,
                "pred_building": pred.get("pred_building", ""),
                "pred_corridor": pred.get("pred_corridor", ""),
                "dist_est_m": pred.get("dist_est_m"),
                "abs_err_to_center_m": abs_err_center,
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

    valid = [r for r in frame_rows if r["success"] == 1 and r["dist_est_m"] is not None]
    pred_b, pred_c = majority_vote_scene(valid if valid else frame_rows)
    fused_dist = _fuse_dist(valid if valid else frame_rows, fusion)
    fused_abs_err = None
    if center_m is not None and fused_dist is not None:
        fused_abs_err = abs(float(fused_dist) - float(center_m))

    summary = {
        "combo": combo.name,
        "extractor": combo.extractor,
        "matcher": combo.matcher,
        "building": building,
        "corridor": corridor,
        "sequence_id": sequence_id,
        "fusion": fusion,
        "n_frames": len(frame_rows),
        "gt_seq_start_m": start_m,
        "gt_seq_end_m": end_m,
        "gt_seq_center_m": center_m,
        "pred_building": pred_b,
        "pred_corridor": pred_c,
        "fused_dist_est_m": fused_dist,
        "fused_abs_err_to_center_m": fused_abs_err,
        "corridor_correct": int(pred_c == corridor),
        "building_correct": int(pred_b == building),
        "single_mean_abs_err_to_center_m": float(
            np.mean([r["abs_err_to_center_m"] for r in frame_rows if r["abs_err_to_center_m"] is not None])
        )
        if any(r["abs_err_to_center_m"] is not None for r in frame_rows)
        else None,
        "single_best_abs_err_to_center_m": float(
            np.min([r["abs_err_to_center_m"] for r in frame_rows if r["abs_err_to_center_m"] is not None])
        )
        if any(r["abs_err_to_center_m"] is not None for r in frame_rows)
        else None,
    }
    return frame_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Frames-only sequence localization (DB4).")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--feature_root", required=True, help="Base feature root containing extractor subfolders")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sequence_meta_csv", default="", help="Default: <data_root>/global_meta/all_sequence_meta.csv")
    parser.add_argument("--sequence_id", required=True, help="Sequence id, e.g. Seq5_A / PF_A")
    parser.add_argument("--building", required=True, help="Building name for disambiguation")
    parser.add_argument("--corridor", required=True, help="Corridor id for disambiguation")
    parser.add_argument("--combos", default="superpoint+lightglue")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--method", choices=["nearest", "weighted"], default="weighted")
    parser.add_argument("--fusion", choices=["mean", "median", "conf_weighted"], default="conf_weighted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    feature_root = Path(args.feature_root)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    sequence_meta_csv = (
        Path(args.sequence_meta_csv)
        if args.sequence_meta_csv
        else data_root / "global_meta" / "all_sequence_meta.csv"
    )
    seq_rows_all = read_csv_rows(sequence_meta_csv)
    grouped = group_sequence_rows(seq_rows_all)
    key = (args.building, args.corridor, args.sequence_id, "")
    matched_rows: List[Dict] = []
    for (b, c, sid, _stype), rows in grouped.items():
        if b == args.building and c == args.corridor and sid == args.sequence_id:
            matched_rows.extend(rows)
    if not matched_rows:
        raise FileNotFoundError(
            f"No sequence rows found for building={args.building}, corridor={args.corridor}, sequence_id={args.sequence_id}"
        )

    combos = parse_combinations(args.combos)
    try:
        from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing runtime dependency for localization (likely torch). "
            "Please install requirements in your ceiling localization environment."
        ) from exc
    all_frame_rows: List[Dict] = []
    all_summary_rows: List[Dict] = []
    for combo in combos:
        frame_rows, summary = _run_one_sequence(
            data_root=data_root,
            sequence_rows=matched_rows,
            combo=combo,
            feature_root_base=feature_root,
            device=args.device,
            topk=args.topk,
            method=args.method,
            fusion=args.fusion,
        )
        all_frame_rows.extend(frame_rows)
        all_summary_rows.append(summary)

    write_csv(out_root / "sequence_frames_results.csv", all_frame_rows)
    write_csv(out_root / "sequence_fusion_summary.csv", all_summary_rows)
    print(f"[INFO] frame results: {out_root / 'sequence_frames_results.csv'}")
    print(f"[INFO] fusion summary: {out_root / 'sequence_fusion_summary.csv'}")


if __name__ == "__main__":
    main()
