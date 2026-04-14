from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from evaluation_utils import (
    group_sequence_rows,
    linear_interp_distance,
    parse_combinations,
    read_csv_rows,
    resolve_sequence_frames,
    safe_float,
    write_csv,
)


def _candidate_score(c: Dict) -> float:
    inliers = float(max(c.get("inliers", 0), 0))
    matches = float(max(c.get("matches", 0), 1))
    ratio = inliers / matches
    conf = float(max(c.get("avg_conf", 0.0), 0.0))
    sim = float(max(c.get("similarity", 0.0), 0.0))
    return float(np.log1p(inliers) + 0.8 * ratio + 1.2 * conf + 0.8 * sim)


def _stable_softmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    z = x - float(np.max(x))
    exp = np.exp(z)
    s = float(exp.sum())
    if s <= 0:
        return np.full_like(x, 1.0 / float(max(1, x.size)))
    return exp / s


def _norm_path_str(p: Path) -> str:
    return str(p).replace("\\", "/").lower()


def _build_frame_gt_map(data_root: Path, frame_gt_csv: Path | None) -> Dict[str, float]:
    if frame_gt_csv is None or not frame_gt_csv.exists():
        return {}
    rows = read_csv_rows(frame_gt_csv)
    out: Dict[str, float] = {}
    for r in rows:
        gt = safe_float(r.get("gt_dist_m"))
        if gt is None:
            gt = safe_float(r.get("gt_distance_m"))
        if gt is None:
            continue
        p_raw = str(r.get("frame_path") or r.get("query_path") or "").strip()
        if p_raw:
            p = Path(p_raw)
            if not p.is_absolute():
                p = data_root / p
            out[_norm_path_str(p)] = float(gt)
    return out


def _transition_score(
    prev_state: Dict,
    cur_state: Dict,
    move_sigma: float,
    scene_switch_penalty: float,
    cur_emit_prob: float,
    cur_margin: float,
) -> float:
    prev_dist = float(prev_state["dist_m"])
    cur_dist = float(cur_state["dist_m"])
    jump = abs(cur_dist - prev_dist)
    # Strong frame evidence should be allowed to override temporal prior.
    confidence = float(np.clip(cur_emit_prob + 0.5 * cur_margin, 0.0, 1.0))
    obs_relax = 1.0 / (1.0 + 4.0 * confidence)
    score = -0.5 * (jump / max(move_sigma, 1e-6)) ** 2 * obs_relax
    same_scene = (
        str(prev_state.get("building", "")) == str(cur_state.get("building", ""))
        and str(prev_state.get("corridor", "")) == str(cur_state.get("corridor", ""))
    )
    if not same_scene:
        score -= float(scene_switch_penalty) * (0.45 + 0.55 * obs_relax)
    elif jump <= max(move_sigma, 1e-6):
        score += 0.05 * (1.0 - confidence)
    return float(score)


def _build_frame_states(frame_pred: Dict, topn: int = 6) -> List[Dict]:
    cands = list(frame_pred.get("candidates", []))
    if cands:
        cands = sorted(cands, key=_candidate_score, reverse=True)[: max(1, int(topn))]
        base = np.array([_candidate_score(c) for c in cands], dtype=np.float32)
        if base.size == 1:
            probs = np.array([1.0], dtype=np.float32)
        else:
            temp = float(np.clip(np.std(base), 0.25, 1.5))
            logits = (base - float(np.max(base))) / max(temp, 1e-6)
            probs = _stable_softmax(logits.astype(np.float32))
        margin = float(probs[0] - probs[1]) if probs.size > 1 else float(probs[0])
        return [
            {
                "building": c.get("building", ""),
                "corridor": c.get("corridor", ""),
                "dist_m": float(c.get("dist_m", 0.0)),
                "emit": float(np.log(max(float(probs[i]), 1e-6)) * 3.0),
                "emit_prob": float(probs[i]),
                "emit_margin": margin,
                "inliers": int(c.get("inliers", 0)),
                "avg_conf": float(c.get("avg_conf", 0.0)),
                "similarity": float(c.get("similarity", 0.0)),
            }
            for i, c in enumerate(cands)
        ]

    # Fallback if no top-k candidates survive.
    if frame_pred.get("dist_est_m") is not None:
        return [
            {
                "building": str(frame_pred.get("pred_building", "")),
                "corridor": str(frame_pred.get("pred_corridor", "")),
                "dist_m": float(frame_pred.get("dist_est_m")),
                "emit": -5.0,
                "emit_prob": 0.0,
                "emit_margin": 0.0,
                "inliers": int(frame_pred.get("best_inliers", 0)),
                "avg_conf": float(frame_pred.get("best_avg_conf", 0.0)),
                "similarity": float(frame_pred.get("best_similarity", 0.0)),
            }
        ]
    return []


def _viterbi_smooth(states_by_frame: List[List[Dict]], move_sigma: float, scene_switch_penalty: float) -> List[Dict]:
    if not states_by_frame:
        return []
    if any(len(s) == 0 for s in states_by_frame):
        # Keep shape aligned: replace empty frame states with previous best scene and neutral score.
        for i, ss in enumerate(states_by_frame):
            if ss:
                continue
            if i == 0:
                states_by_frame[i] = [
                    {
                        "building": "",
                        "corridor": "",
                        "dist_m": 0.0,
                        "emit": -10.0,
                        "emit_prob": 0.0,
                        "emit_margin": 0.0,
                        "inliers": 0,
                        "avg_conf": 0.0,
                        "similarity": 0.0,
                    }
                ]
            else:
                prev = states_by_frame[i - 1][0]
                states_by_frame[i] = [{**prev, "emit": -10.0, "emit_prob": 0.0, "emit_margin": 0.0}]

    dp: List[np.ndarray] = []
    back: List[np.ndarray] = []
    first = np.array([float(s["emit"]) for s in states_by_frame[0]], dtype=np.float32)
    dp.append(first)
    back.append(np.full((len(states_by_frame[0]),), -1, dtype=np.int32))

    for t in range(1, len(states_by_frame)):
        prev_states = states_by_frame[t - 1]
        cur_states = states_by_frame[t]
        cur_dp = np.full((len(cur_states),), -1e18, dtype=np.float32)
        cur_back = np.full((len(cur_states),), -1, dtype=np.int32)
        for j, cur in enumerate(cur_states):
            best_score = -1e18
            best_i = -1
            for i, prev in enumerate(prev_states):
                s = (
                    float(dp[t - 1][i])
                    + _transition_score(
                        prev,
                        cur,
                        move_sigma,
                        scene_switch_penalty,
                        cur_emit_prob=float(cur.get("emit_prob", 0.0)),
                        cur_margin=float(cur.get("emit_margin", 0.0)),
                    )
                    + float(cur["emit"])
                )
                if s > best_score:
                    best_score = s
                    best_i = i
            cur_dp[j] = best_score
            cur_back[j] = best_i
        dp.append(cur_dp)
        back.append(cur_back)

    path: List[Dict] = []
    j = int(np.argmax(dp[-1]))
    for t in range(len(states_by_frame) - 1, -1, -1):
        state = states_by_frame[t][j]
        path.append(state)
        j_prev = int(back[t][j]) if t > 0 else -1
        j = max(j_prev, 0)
    path.reverse()
    return path


def _mean_or_none(vals: List[float | None]) -> float | None:
    vv = [float(v) for v in vals if v is not None]
    if not vv:
        return None
    return float(np.mean(vv))


def _p95_or_none(vals: List[float]) -> float | None:
    if not vals:
        return None
    arr = np.array(vals, dtype=np.float32)
    return float(np.percentile(arr, 95))


def _count_scene_switches(rows: List[Tuple[str, str]]) -> int:
    if not rows:
        return 0
    c = 0
    for i in range(1, len(rows)):
        if rows[i] != rows[i - 1]:
            c += 1
    return c


def main() -> None:
    parser = argparse.ArgumentParser(description="Ceiling Localization Experiment D: PF/temporal consistency evaluation.")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--feature_root", required=True, help="Base feature root")
    parser.add_argument("--output_root", required=True, help="Suggested: results/temporal_consistency")
    parser.add_argument("--sequence_meta_csv", default="", help="Default: <data_root>/global_meta/all_sequence_meta.csv")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--method", choices=["nearest", "weighted"], default="weighted")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--combos", default="")
    parser.add_argument(
        "--frame_gt_csv",
        default="",
        help="Optional per-frame GT CSV. If provided, evaluation uses exact frame GT distances.",
    )
    parser.add_argument("--pf_topn_states", type=int, default=6)
    parser.add_argument("--move_sigma", type=float, default=1.5)
    parser.add_argument("--scene_switch_penalty", type=float, default=8.0)
    parser.add_argument(
        "--large_jump_threshold_m",
        type=float,
        default=2.5,
        help="Distance jump threshold for instability flagging.",
    )
    parser.add_argument(
        "--temporal_method",
        choices=["particle_filter", "hmm_viterbi"],
        default="particle_filter",
        help="Implemented as HMM/Viterbi for deterministic stability.",
    )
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
    frame_gt_map = _build_frame_gt_map(
        data_root=data_root,
        frame_gt_csv=Path(args.frame_gt_csv) if args.frame_gt_csv else None,
    )
    try:
        from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing runtime dependency for localization (likely torch). "
            "Please install requirements in your ceiling localization environment."
        ) from exc

    seq_rows = read_csv_rows(seq_csv)
    groups = group_sequence_rows(seq_rows)
    pf_keys = [
        k
        for k in groups.keys()
        if ("particle" in k[3]) or k[3].startswith("pf") or k[2].lower().startswith("pf")
    ]
    if not pf_keys:
        raise RuntimeError(f"No PF/particle sequences found in {seq_csv}")

    frame_compare_rows: List[Dict] = []
    seq_compare_rows: List[Dict] = []
    combo_summary_rows: List[Dict] = []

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

        combo_seq_rows: List[Dict] = []
        for key in sorted(pf_keys):
            building, corridor, sequence_id, sequence_type = key
            meta_rows = groups[key]
            frames = resolve_sequence_frames(data_root, building, corridor, sequence_id, meta_rows)
            if not frames:
                continue

            start_m = safe_float(meta_rows[0].get("start_m"))
            end_m = safe_float(meta_rows[0].get("end_m"))

            raw_preds: List[Dict] = []
            states_by_frame: List[List[Dict]] = []
            for i, fr in enumerate(frames, start=1):
                pred = engine.localize_path(Path(fr["frame_path"]))
                raw_preds.append(pred)
                states_by_frame.append(_build_frame_states(pred, topn=args.pf_topn_states))

            # NOTE:
            # PF/temporal smoothing inference intentionally does NOT use GT.
            # It only uses frame-wise localization outputs + top-k candidate likelihoods + temporal continuity prior.
            # GT (if available) is only used after inference for evaluation columns.
            path = _viterbi_smooth(
                states_by_frame=states_by_frame,
                move_sigma=args.move_sigma,
                scene_switch_penalty=args.scene_switch_penalty,
            )

            single_abs_list: List[float | None] = []
            pf_abs_list: List[float | None] = []
            single_jumps: List[float] = []
            pf_jumps: List[float] = []
            single_large_jump_cnt = 0
            pf_large_jump_cnt = 0
            single_scene_trace: List[Tuple[str, str]] = []
            pf_scene_trace: List[Tuple[str, str]] = []

            prev_single_dist: float | None = None
            prev_pf_dist: float | None = None
            n_gt_frames = 0
            for i, (fr, raw, sm) in enumerate(zip(frames, raw_preds, path), start=1):
                gt_interp = linear_interp_distance(i, len(frames), start_m, end_m)
                frame_path_abs = Path(fr["frame_path"])
                gt_frame = frame_gt_map.get(_norm_path_str(frame_path_abs))
                gt_eval = gt_frame if gt_frame is not None else gt_interp
                has_frame_gt = gt_eval is not None
                if has_frame_gt:
                    n_gt_frames += 1
                raw_dist = safe_float(raw.get("dist_est_m"))
                sm_dist = safe_float(sm.get("dist_m"))
                raw_abs = abs(raw_dist - gt_eval) if (raw_dist is not None and gt_eval is not None) else None
                sm_abs = abs(sm_dist - gt_eval) if (sm_dist is not None and gt_eval is not None) else None
                single_abs_list.append(raw_abs)
                pf_abs_list.append(sm_abs)

                single_jump = None
                pf_jump = None
                if prev_single_dist is not None and raw_dist is not None:
                    single_jump = abs(raw_dist - prev_single_dist)
                    single_jumps.append(single_jump)
                    if single_jump >= args.large_jump_threshold_m:
                        single_large_jump_cnt += 1
                if prev_pf_dist is not None and sm_dist is not None:
                    pf_jump = abs(sm_dist - prev_pf_dist)
                    pf_jumps.append(pf_jump)
                    if pf_jump >= args.large_jump_threshold_m:
                        pf_large_jump_cnt += 1
                if raw_dist is not None:
                    prev_single_dist = raw_dist
                if sm_dist is not None:
                    prev_pf_dist = sm_dist

                raw_scene = (str(raw.get("pred_building", "")), str(raw.get("pred_corridor", "")))
                sm_scene = (str(sm.get("building", "")), str(sm.get("corridor", "")))
                single_scene_trace.append(raw_scene)
                pf_scene_trace.append(sm_scene)

                frame_compare_rows.append(
                    {
                        "combo": combo.name,
                        "extractor": combo.extractor,
                        "matcher": combo.matcher,
                        "building": building,
                        "corridor": corridor,
                        "sequence_id": sequence_id,
                        "sequence_type": sequence_type,
                        "frame_index": fr.get("frame_index", i),
                        "frame_name": fr.get("frame_name", Path(fr["frame_path"]).name),
                        "frame_path": str(fr["frame_path"]),
                        "gt_interp_m": gt_interp,
                        "gt_frame_m": gt_frame,
                        "gt_eval_m": gt_eval,
                        "has_frame_gt": int(has_frame_gt),
                        "single_pred_building": raw.get("pred_building", ""),
                        "single_pred_corridor": raw.get("pred_corridor", ""),
                        "single_dist_est_m": raw_dist,
                        "single_abs_err_m": raw_abs,
                        "pf_pred_building": sm.get("building", ""),
                        "pf_pred_corridor": sm.get("corridor", ""),
                        "pf_dist_est_m": sm_dist,
                        "pf_abs_err_m": sm_abs,
                        "single_jump_m": single_jump,
                        "pf_jump_m": pf_jump,
                        "single_large_jump": int(single_jump is not None and single_jump >= args.large_jump_threshold_m),
                        "pf_large_jump": int(pf_jump is not None and pf_jump >= args.large_jump_threshold_m),
                        "single_corridor_correct": int(str(raw.get("pred_corridor", "")) == corridor),
                        "pf_corridor_correct": int(str(sm.get("corridor", "")) == corridor),
                        "single_building_correct": int(str(raw.get("pred_building", "")) == building),
                        "pf_building_correct": int(str(sm.get("building", "")) == building),
                        "temporal_method": args.temporal_method,
                        "move_sigma": args.move_sigma,
                        "scene_switch_penalty": args.scene_switch_penalty,
                    }
                )

            seq_row = {
                "combo": combo.name,
                "extractor": combo.extractor,
                "matcher": combo.matcher,
                "building": building,
                "corridor": corridor,
                "sequence_id": sequence_id,
                "sequence_type": sequence_type,
                "n_frames": len(frames),
                "start_m": start_m,
                "end_m": end_m,
                "n_gt_frames": int(n_gt_frames),
                "has_frame_gt": int(n_gt_frames > 0),
                "single_mae_interp_m": _mean_or_none(single_abs_list) if n_gt_frames > 0 else None,
                "pf_mae_interp_m": _mean_or_none(pf_abs_list) if n_gt_frames > 0 else None,
                "single_jump_mean_m": float(np.mean(single_jumps)) if single_jumps else None,
                "pf_jump_mean_m": float(np.mean(pf_jumps)) if pf_jumps else None,
                "single_jump_p95_m": _p95_or_none(single_jumps),
                "pf_jump_p95_m": _p95_or_none(pf_jumps),
                "single_large_jump_count": int(single_large_jump_cnt),
                "pf_large_jump_count": int(pf_large_jump_cnt),
                "single_large_jump_rate": float(single_large_jump_cnt / max(len(single_jumps), 1)),
                "pf_large_jump_rate": float(pf_large_jump_cnt / max(len(pf_jumps), 1)),
                "single_scene_switches": _count_scene_switches(single_scene_trace),
                "pf_scene_switches": _count_scene_switches(pf_scene_trace),
                "single_corridor_acc": float(np.mean([1 if s[1] == corridor else 0 for s in single_scene_trace])),
                "pf_corridor_acc": float(np.mean([1 if s[1] == corridor else 0 for s in pf_scene_trace])),
                "single_building_acc": float(np.mean([1 if s[0] == building else 0 for s in single_scene_trace])),
                "pf_building_acc": float(np.mean([1 if s[0] == building else 0 for s in pf_scene_trace])),
                "temporal_method": args.temporal_method,
                "move_sigma": args.move_sigma,
                "scene_switch_penalty": args.scene_switch_penalty,
            }
            seq_compare_rows.append(seq_row)
            combo_seq_rows.append(seq_row)

        if combo_seq_rows:
            combo_summary_rows.append(
                {
                    "combo": combo.name,
                    "n_sequences": len(combo_seq_rows),
                    "n_sequences_with_gt": int(sum(1 for r in combo_seq_rows if int(r.get("has_frame_gt", 0)) == 1)),
                    "single_mae_interp_m_mean": _mean_or_none([r.get("single_mae_interp_m") for r in combo_seq_rows]),
                    "pf_mae_interp_m_mean": _mean_or_none([r.get("pf_mae_interp_m") for r in combo_seq_rows]),
                    "single_jump_mean_m_mean": _mean_or_none([r.get("single_jump_mean_m") for r in combo_seq_rows]),
                    "pf_jump_mean_m_mean": _mean_or_none([r.get("pf_jump_mean_m") for r in combo_seq_rows]),
                    "single_jump_p95_m_mean": _mean_or_none([r.get("single_jump_p95_m") for r in combo_seq_rows]),
                    "pf_jump_p95_m_mean": _mean_or_none([r.get("pf_jump_p95_m") for r in combo_seq_rows]),
                    "single_large_jump_rate_mean": _mean_or_none([r.get("single_large_jump_rate") for r in combo_seq_rows]),
                    "pf_large_jump_rate_mean": _mean_or_none([r.get("pf_large_jump_rate") for r in combo_seq_rows]),
                    "single_scene_switches_mean": _mean_or_none([r.get("single_scene_switches") for r in combo_seq_rows]),
                    "pf_scene_switches_mean": _mean_or_none([r.get("pf_scene_switches") for r in combo_seq_rows]),
                    "single_corridor_acc_mean": _mean_or_none([r.get("single_corridor_acc") for r in combo_seq_rows]),
                    "pf_corridor_acc_mean": _mean_or_none([r.get("pf_corridor_acc") for r in combo_seq_rows]),
                    "single_building_acc_mean": _mean_or_none([r.get("single_building_acc") for r in combo_seq_rows]),
                    "pf_building_acc_mean": _mean_or_none([r.get("pf_building_acc") for r in combo_seq_rows]),
                    "temporal_method": args.temporal_method,
                }
            )

    write_csv(out_root / "pf_per_frame_compare.csv", frame_compare_rows)
    write_csv(out_root / "pf_per_sequence_compare.csv", seq_compare_rows)
    write_csv(out_root / "pf_summary_by_combo.csv", combo_summary_rows)
    print(f"[INFO] per-frame compare: {out_root / 'pf_per_frame_compare.csv'}")
    print(f"[INFO] per-sequence compare: {out_root / 'pf_per_sequence_compare.csv'}")
    print(f"[INFO] summary by combo: {out_root / 'pf_summary_by_combo.csv'}")


if __name__ == "__main__":
    main()
