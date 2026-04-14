from __future__ import annotations

from typing import Dict, List

import numpy as np


def _quality_score(c: Dict) -> float:
    inliers = float(max(c.get("inliers", 0), 0))
    matches = float(max(c.get("matches", 0), 1))
    conf = float(np.clip(c.get("avg_conf", 0.0), 0.0, 1.0))
    sim = float(max(c.get("similarity", 0.0), 0.0))
    ratio = inliers / matches
    # Composite geometric reliability score.
    return (inliers + 1e-3) * (0.3 + conf) * (0.2 + ratio) * (1.0 + sim)


def _inlier_ratio(c: Dict) -> float:
    return float(max(c.get("inliers", 0), 0)) / float(max(c.get("matches", 0), 1))


def _weighted_mean(values: np.ndarray, weights: np.ndarray, fallback: float) -> float:
    w_sum = float(weights.sum())
    if w_sum <= 0:
        return float(fallback)
    return float((values * weights).sum() / w_sum)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    if values.size == 1:
        return float(values[0])
    if float(weights.sum()) <= 0:
        return float(np.median(values))
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w) / float(w.sum())
    idx = int(np.searchsorted(cdf, 0.5, side="left"))
    idx = max(0, min(idx, len(v) - 1))
    return float(v[idx])


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if values.size == 0:
        return 0.0
    qq = float(np.clip(q, 0.0, 1.0))
    if values.size == 1:
        return float(values[0])
    if float(weights.sum()) <= 0:
        return float(np.quantile(values, qq))
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w) / float(w.sum())
    idx = int(np.searchsorted(cdf, qq, side="left"))
    idx = max(0, min(idx, len(v) - 1))
    return float(v[idx])


def _distance_mode(values: np.ndarray, weights: np.ndarray, spread: float) -> float:
    if values.size == 0:
        return 0.0
    if values.size <= 2:
        return _weighted_median(values, weights)
    sigma = max(0.8, min(3.0, 1.1 + 0.8 * float(spread)))
    # Kernel density over candidate distances: favors dense local bands over isolated peaks.
    dmat = values[:, None] - values[None, :]
    kernel = np.exp(-0.5 * np.square(dmat / max(sigma, 1e-6)))
    w = np.maximum(weights, 1e-6)
    dens = kernel @ w
    mode_idx = int(np.argmax(dens))
    radius = max(1.0, 1.2 * sigma)
    mask = np.abs(values - values[mode_idx]) <= radius
    return _weighted_mean(values[mask], w[mask], float(values[mode_idx]))


def estimate_distance(
    candidates: List[Dict],
    method: str = "nearest",
    topm: int = 3,
) -> Dict:
    if not candidates:
        raise ValueError("No candidates provided for distance estimation.")

    ranked = sorted(candidates, key=lambda x: (_quality_score(x), x.get("similarity", 0.0)), reverse=True)
    topm = max(1, min(topm, len(ranked)))
    pool = ranked[:topm]

    # Scene-level voting to suppress occasional cross-building corridor confusions.
    scene_scores: Dict[tuple[str, str], float] = {}
    scene_support: Dict[tuple[str, str], int] = {}
    for c in pool:
        key = (str(c.get("building", "")), str(c.get("corridor", "")))
        sim = float(max(c.get("similarity", 0.0), 0.0))
        # Blend geometric quality with retrieval similarity for cross-domain robustness.
        scene_scores[key] = scene_scores.get(key, 0.0) + _quality_score(c) * (0.65 + 0.7 * sim)
        scene_support[key] = scene_support.get(key, 0) + 1
    for k, n in scene_support.items():
        scene_scores[k] *= 1.0 + 0.08 * float(np.log1p(n))
    scene_ranked = sorted(scene_scores.items(), key=lambda kv: kv[1], reverse=True)
    best_scene = scene_ranked[0][0]
    best_scene_score = float(scene_ranked[0][1])
    second_scene_score = float(scene_ranked[1][1]) if len(scene_ranked) > 1 else 0.0
    scene_margin = (best_scene_score - second_scene_score) / max(best_scene_score, 1e-6)

    scene_candidates = [
        c for c in pool if (str(c.get("building", "")), str(c.get("corridor", ""))) == best_scene
    ]
    if not scene_candidates:
        scene_candidates = pool

    scene_candidates = sorted(
        scene_candidates, key=lambda x: (_quality_score(x), x.get("similarity", 0.0)), reverse=True
    )
    best = scene_candidates[0]

    if method == "nearest":
        dist_est = float(best["dist_m"])
    elif method == "weighted":
        # Robust local interpolation around the best geometric match + retrieval prior.
        # This reduces tail errors from repetitive texture or low-texture ambiguity.
        p = 1.0
        rel_eps = 0.25
        min_inliers = 2
        min_conf = 0.1
        min_ratio = 0.08
        dominance_ratio = 1.35

        conf_vals_scene = np.array([float(c.get("avg_conf", 0.0)) for c in scene_candidates], dtype=np.float32)
        conf_scale = float(conf_vals_scene.max()) if conf_vals_scene.size > 0 else 0.0
        # Classic matcher confidence is on a much smaller scale than LightGlue/SuperGlue.
        use_abs_conf_gate = conf_scale >= 0.1

        filtered = [
            c
            for c in scene_candidates
            if c.get("inliers", 0) >= min_inliers
            and ((not use_abs_conf_gate) or c.get("avg_conf", 0.0) >= min_conf)
            and _inlier_ratio(c) >= min_ratio
        ]
        if not filtered:
            filtered = scene_candidates

        best_dist = float(best["dist_m"])
        best_inliers = float(best.get("inliers", 0))
        best_conf = float(best.get("avg_conf", 0.0))
        best_ratio = _inlier_ratio(best)
        best_conf_rel = best_conf / max(conf_scale, 1e-6) if conf_scale > 0 else 0.0

        second_score = _quality_score(filtered[1]) if len(filtered) >= 2 else 0.0
        best_score = _quality_score(best)

        conf_bad = use_abs_conf_gate and (best_conf < min_conf)
        if best_inliers < min_inliers or conf_bad:
            alpha = 0.0
        else:
            dominance = best_score / max(second_score, 1e-6)
            if dominance >= dominance_ratio and (not conf_bad) and best_ratio >= min_ratio:
                alpha = 1.0
            else:
                a_dom = float(np.clip((dominance - 1.0) / 0.8, 0.0, 1.0))
                if use_abs_conf_gate:
                    a_conf = float(np.clip(best_conf / 0.6, 0.0, 1.0))
                else:
                    a_conf = float(np.clip(best_conf_rel / 0.8, 0.0, 1.0))
                a_ratio = float(np.clip(best_ratio / 0.25, 0.0, 1.0))
                alpha = a_dom * a_conf * a_ratio
        # Avoid over-trusting a single local match in repetitive corridors.
        alpha = min(alpha, 0.92)
        alpha *= float(np.clip(0.75 + scene_margin, 0.55, 1.0))

        local_radius = max(1.5, 0.12 * max(best_dist, 1.0))
        if scene_margin < 0.15:
            local_radius = max(local_radius, 2.2)
        local = [c for c in filtered if abs(float(c["dist_m"]) - best_dist) <= local_radius]
        min_local = min(3, len(filtered))
        if len(local) < min_local:
            local = sorted(filtered, key=lambda c: abs(float(c["dist_m"]) - best_dist))[:min_local]
        if not local:
            local = [best]

        d_local = np.array([float(c["dist_m"]) for c in local], dtype=np.float32)
        inliers_local = np.array([float(c.get("inliers", 0)) for c in local], dtype=np.float32)
        conf_local = np.array([float(c.get("avg_conf", 0.0)) for c in local], dtype=np.float32)
        ratio_local = np.array([_inlier_ratio(c) for c in local], dtype=np.float32)
        rel_local = np.abs(d_local - best_dist)
        geom_decay = 1.0 / np.power(rel_local + rel_eps, p)
        if use_abs_conf_gate:
            conf_term = 0.2 + conf_local
        else:
            conf_local_rel = conf_local / max(conf_scale, 1e-6) if conf_scale > 0 else np.ones_like(conf_local)
            conf_term = 0.2 + np.clip(conf_local_rel, 0.0, 1.0)
        w_geom = inliers_local * conf_term * (0.2 + ratio_local) * geom_decay
        geom_dist = _weighted_mean(d_local, w_geom, best_dist)

        d_ret = np.array([float(c["dist_m"]) for c in scene_candidates], dtype=np.float32)
        s_ret = np.array([float(max(c.get("similarity", 0.0), 0.0)) for c in scene_candidates], dtype=np.float32)
        conf_ret = np.array([float(max(c.get("avg_conf", 0.0), 0.0)) for c in scene_candidates], dtype=np.float32)
        ratio_ret = np.array([_inlier_ratio(c) for c in scene_candidates], dtype=np.float32)
        q_cons = np.array([_quality_score(c) for c in scene_candidates], dtype=np.float32)

        # Consensus across same-scene candidates to suppress long-range outliers.
        w_cons = (0.1 + s_ret) * (0.1 + q_cons)
        consensus_dist = _weighted_median(d_ret, w_cons)
        dev = np.abs(d_ret - consensus_dist)
        mad = _weighted_median(dev, w_cons)
        spread = max(1e-3, 1.4826 * mad)
        consensus_radius = max(1.5, min(8.0, 2.8 * spread + 0.5))
        mode_dist = _distance_mode(d_ret, w_cons, spread)
        anchor_dist = 0.55 * mode_dist + 0.45 * consensus_dist

        # Retrieval prior with robust distance decay around consensus.
        w_ret_base = s_ret * (0.2 + conf_ret) * (0.2 + ratio_ret)
        robust_scale = max(1.0, 2.0 * spread)
        dev_mode = np.abs(d_ret - mode_dist)
        dev_anchor = np.minimum(dev, dev_mode)
        robust_decay = 1.0 / (1.0 + np.square(dev_anchor / robust_scale))
        w_ret = w_ret_base * robust_decay
        ret_dist = _weighted_mean(d_ret, w_ret, best_dist)

        geo_dev = abs(geom_dist - anchor_dist)
        geo_gate = max(0.8, 1.2 * spread)
        if geo_dev > geo_gate:
            alpha *= 0.5
        raw_dist = float(alpha * geom_dist + (1.0 - alpha) * ret_dist)
        raw_trust = float(np.clip(alpha, 0.0, 1.0))
        deviation = abs(raw_dist - consensus_dist)
        geo_disagree = float(np.clip((geo_dev - geo_gate) / max(1.0, 1.8 * spread), 0.0, 1.0))
        if deviation > consensus_radius:
            dominance_term = float(np.clip((best_score / max(second_score, 1e-6) - 1.0) / 1.5, 0.0, 1.0))
            raw_trust = float(np.clip(0.5 * alpha + 0.5 * dominance_term, 0.0, 1.0))
            pull = float(np.clip((deviation - consensus_radius) / max(consensus_radius, 1e-6), 0.0, 1.0))
            beta = (1.0 - raw_trust) * pull
            beta = max(beta, 0.35 * geo_disagree)
            dist_est = float((1.0 - beta) * raw_dist + beta * consensus_dist)
        else:
            dist_est = raw_dist

        scene_uncertain = float(np.clip((0.22 - scene_margin) / 0.22, 0.0, 1.0))
        spread_uncertain = float(np.clip((spread - 0.8) / 2.8, 0.0, 1.0))
        uncertainty = max(scene_uncertain, spread_uncertain)
        if uncertainty > 0.0:
            pull_base = max(1.0 - raw_trust, geo_disagree)
            gamma = float(np.clip(pull_base * (0.35 + 0.50 * uncertainty), 0.0, 0.82))
            dist_est = float((1.0 - gamma) * dist_est + gamma * anchor_dist)

        d_min = float(np.min(d_ret))
        d_max = float(np.max(d_ret))
        q_lo = _weighted_quantile(d_ret, w_cons, 0.1)
        q_hi = _weighted_quantile(d_ret, w_cons, 0.9)
        clip_slack = max(0.6, 1.1 * spread)
        clip_lo = max(d_min - 0.5, q_lo - clip_slack)
        clip_hi = min(d_max + 0.5, q_hi + clip_slack)
        if uncertainty > 0.35 or geo_disagree > 0.35:
            anchor_slack = max(1.2, 2.6 * spread)
            clip_lo = max(clip_lo, anchor_dist - anchor_slack)
            clip_hi = min(clip_hi, anchor_dist + anchor_slack)
        if clip_lo >= clip_hi:
            clip_lo, clip_hi = d_min - 0.5, d_max + 0.5
        dist_est = float(np.clip(dist_est, clip_lo, clip_hi))
    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "building": best_scene[0],
        "corridor": best_scene[1],
        "dist_est_m": dist_est,
        "best_ref_filename": best["ref_filename"],
        "best_inliers": int(best.get("inliers", 0)),
        "topk_report": candidates,
    }
