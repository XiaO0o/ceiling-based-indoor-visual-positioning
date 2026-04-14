from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from evaluation_utils import Combo, safe_float


def _norm_text(value: object) -> str:
    return str(value or "").strip()


def _normalize_scene_key(building: object, corridor: object) -> Tuple[str, str]:
    return _norm_text(building).lower(), _norm_text(corridor).lower()


def _scene_from_row(row: Dict[str, object]) -> Optional[Tuple[str, str]]:
    building = ""
    for key in ("building", "pred_building", "gt_building", "scene_building"):
        text = _norm_text(row.get(key))
        if text:
            building = text
            break

    corridor = ""
    for key in ("corridor", "pred_corridor", "gt_corridor", "corridor_id", "scene_corridor"):
        text = _norm_text(row.get(key))
        if text:
            corridor = text
            break

    if building and corridor:
        return building, corridor

    scene_id = _norm_text(row.get("scene_id") or row.get("scene") or row.get("scene_name"))
    if not scene_id:
        return None

    tokens = [tok for tok in scene_id.replace("-", "_").split("_") if tok]
    if len(tokens) >= 2 and tokens[1].upper().startswith("C"):
        return tokens[0], tokens[1].upper()
    return None


def _distance_from_row(row: Dict[str, object]) -> Optional[float]:
    for key in ("dist_m", "distance_m", "pred_distance_m", "position_m", "distance", "dist"):
        value = safe_float(row.get(key))
        if value is not None:
            return float(value)
    return None


def _read_scene_bounds_csv(csv_path: Path) -> Dict[Tuple[str, str], Tuple[float, float]]:
    bounds: Dict[Tuple[str, str], Tuple[float, float]] = {}
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                scene = _scene_from_row(row)
                if scene is None:
                    continue
                distance = _distance_from_row(row)
                if distance is None:
                    continue

                key = _normalize_scene_key(scene[0], scene[1])
                if key in bounds:
                    low, high = bounds[key]
                    bounds[key] = (min(low, distance), max(high, distance))
                else:
                    bounds[key] = (float(distance), float(distance))
    except Exception:
        return {}
    return bounds


def load_scene_distance_bounds(
    data_root: Path,
    feature_root: Path,
    combos: Sequence[Combo],
) -> Tuple[Dict[Tuple[str, str], Tuple[float, float]], List[str]]:
    source_files: List[Path] = [data_root / "global_meta" / "all_reference_index.csv"]
    for combo in combos:
        source_files.append(feature_root / combo.extractor / "ref_meta.csv")

    scene_bounds: Dict[Tuple[str, str], Tuple[float, float]] = {}
    loaded_sources: List[str] = []
    seen = set()
    for csv_path in source_files:
        key = str(csv_path).lower()
        if key in seen:
            continue
        seen.add(key)
        if not csv_path.exists():
            continue

        bounds = _read_scene_bounds_csv(csv_path)
        if not bounds:
            continue

        loaded_sources.append(str(csv_path))
        for scene_key, (low, high) in bounds.items():
            if scene_key in scene_bounds:
                cur_low, cur_high = scene_bounds[scene_key]
                scene_bounds[scene_key] = (min(cur_low, low), max(cur_high, high))
            else:
                scene_bounds[scene_key] = (low, high)

    return scene_bounds, loaded_sources


def _estimate_confidence(best_inliers: float, best_avg_conf: float, best_similarity: float) -> float:
    inlier_score = 1.0 - float(np.exp(-max(0.0, best_inliers) / 140.0))
    avg_conf = float(np.clip(best_avg_conf, 0.0, 1.0))
    similarity = float(np.clip(best_similarity, 0.0, 1.0))
    score = 0.55 * inlier_score + 0.25 * avg_conf + 0.20 * similarity
    return float(np.clip(score, 0.0, 1.0))


def _prediction_weight(pred: Dict) -> float:
    inliers = max(0.0, safe_float(pred.get("best_inliers"), 0.0) or 0.0)
    avg_conf = max(0.0, safe_float(pred.get("best_avg_conf"), 0.0) or 0.0)
    similarity = max(0.0, safe_float(pred.get("best_similarity"), 0.0) or 0.0)
    return max(1e-3, ((inliers + 1.0) ** 0.8) * (0.25 + avg_conf) * (0.60 + similarity))


def _quality_softmax(qualities: np.ndarray, temperature: float) -> np.ndarray:
    if qualities.size == 0:
        return qualities

    q = np.clip(qualities.astype(np.float64), 1e-9, None)
    temp = max(0.05, float(temperature))
    logits = np.log(q)
    logits = (logits - float(np.max(logits))) / temp
    logits = np.clip(logits, -60.0, 60.0)
    exp_vals = np.exp(logits)
    denom = float(np.sum(exp_vals))
    if denom <= 1e-12:
        return np.full(q.shape, 1.0 / q.size, dtype=np.float64)
    return exp_vals / denom


def _clip_distance_to_scene_bounds(
    scene: Tuple[str, str],
    distance_m: float,
    scene_bounds: Dict[Tuple[str, str], Tuple[float, float]],
    margin_m: float,
) -> Tuple[float, float]:
    if not scene_bounds:
        return distance_m, 0.0

    bounds = scene_bounds.get(_normalize_scene_key(scene[0], scene[1]))
    if bounds is None:
        return distance_m, 0.0

    low, high = bounds
    if high < low:
        low, high = high, low

    clipped = float(np.clip(distance_m, low - margin_m, high + margin_m))
    return clipped, abs(clipped - distance_m)


def _refine_distance_from_candidates(
    predictions: Sequence[Dict],
    scene: Tuple[str, str],
    baseline_distance: float,
    fusion_temperature: float,
    candidate_topk: int,
) -> Optional[float]:
    target_scene = _normalize_scene_key(scene[0], scene[1])
    candidate_distances: List[float] = []
    candidate_qualities: List[float] = []

    for pred in predictions:
        model_weight = _prediction_weight(pred)
        candidates = pred.get("candidates")
        if not isinstance(candidates, list):
            continue

        for rank, candidate in enumerate(candidates[: max(1, candidate_topk)]):
            if not isinstance(candidate, dict):
                continue

            c_building = _norm_text(candidate.get("building") or candidate.get("pred_building"))
            c_corridor = _norm_text(candidate.get("corridor") or candidate.get("pred_corridor"))
            if _normalize_scene_key(c_building, c_corridor) != target_scene:
                continue

            dist = safe_float(candidate.get("dist_m"))
            if dist is None:
                dist = safe_float(candidate.get("distance_m"))
            if dist is None:
                dist = safe_float(candidate.get("dist_est_m"))
            if dist is None:
                continue

            inliers = max(0.0, safe_float(candidate.get("inliers"), 0.0) or 0.0)
            avg_conf = max(0.0, safe_float(candidate.get("avg_conf"), 0.0) or 0.0)
            similarity = max(0.0, safe_float(candidate.get("similarity"), 0.0) or 0.0)
            rank_decay = 1.0 / (1.0 + 0.55 * float(rank))

            quality = (
                model_weight
                * rank_decay
                * ((inliers + 1.0) ** 0.5)
                * (0.20 + avg_conf)
                * (0.55 + similarity)
            )
            candidate_distances.append(float(dist))
            candidate_qualities.append(max(1e-6, float(quality)))

    if len(candidate_distances) < 2:
        return None

    d_arr = np.array(candidate_distances, dtype=np.float64)
    q_arr = np.array(candidate_qualities, dtype=np.float64)
    cand_weights = _quality_softmax(q_arr, max(0.25, fusion_temperature * 1.25))
    candidate_distance = float(np.sum(cand_weights * d_arr))

    if d_arr.size >= 3:
        dev = np.abs(d_arr - candidate_distance)
        mad = float(np.median(dev))
        scale = max(0.30, 1.4826 * mad)
        robust = 1.0 / (1.0 + np.square(dev / max(scale, 1e-6)))
        cand_weights = cand_weights * (0.30 + robust)
        cand_weights = cand_weights / max(float(np.sum(cand_weights)), 1e-6)
        candidate_distance = float(np.sum(cand_weights * d_arr))

    spread = float(np.std(d_arr)) if d_arr.size >= 2 else 0.0
    trust = float(np.clip(1.0 - spread / 6.0, 0.15, 0.85))
    blend = 0.25 + 0.45 * trust
    return float((1.0 - blend) * baseline_distance + blend * candidate_distance)


@dataclass
class QualityAwareHierarchicalFusion:
    data_root: Path
    feature_root: Path
    combos: Sequence[Combo]
    device: str = "cpu"
    topk: int = 5
    method: str = "weighted"
    fusion_temperature: float = 0.4
    fusion_dominance_ratio: float = 1.45
    candidate_refinement: bool = True
    candidate_topk: int = 5
    scene_bound_clip: bool = True
    scene_bound_margin_m: float = 0.5
    label: str = "qahf"
    _engines: List[Tuple[str, object]] = field(default_factory=list, init=False, repr=False)
    _scene_bounds: Dict[Tuple[str, str], Tuple[float, float]] = field(default_factory=dict, init=False)
    _scene_bound_sources: List[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        from localization_engine import SingleFrameLocalizer  # pylint: disable=import-outside-toplevel

        for combo in self.combos:
            engine = SingleFrameLocalizer(
                data_root=self.data_root,
                feature_root=self.feature_root / combo.extractor,
                extractor_name=combo.extractor,
                matcher_name=combo.matcher,
                device=self.device,
                topk=self.topk,
                method=self.method,
            )
            self._engines.append((combo.name, engine))

        if self.scene_bound_clip:
            self._scene_bounds, self._scene_bound_sources = load_scene_distance_bounds(
                data_root=self.data_root,
                feature_root=self.feature_root,
                combos=self.combos,
            )

    @property
    def scene_bound_sources(self) -> List[str]:
        return list(self._scene_bound_sources)

    def localize_path(self, query_path: Path, topk_report_n: int = 5) -> Dict:
        started = time.perf_counter()
        valid_preds: List[Dict] = []
        topk_pool: List[Dict] = []
        runtime_errors: List[str] = []
        feature_ms = 0.0
        retrieval_ms = 0.0
        match_ms = 0.0

        for combo_name, engine in self._engines:
            try:
                pred = engine.localize_path(query_path, topk_report_n=max(5, int(topk_report_n)))
            except Exception as exc:
                runtime_errors.append(f"{combo_name}: {exc}")
                continue

            feature_ms += float(safe_float(pred.get("feature_ms"), 0.0) or 0.0)
            retrieval_ms += float(safe_float(pred.get("retrieval_ms"), 0.0) or 0.0)
            match_ms += float(safe_float(pred.get("match_ms"), 0.0) or 0.0)

            topk_report = pred.get("topk_report")
            if isinstance(topk_report, list):
                for item in topk_report:
                    if not isinstance(item, dict):
                        continue
                    enriched = dict(item)
                    enriched["_combo"] = combo_name
                    topk_pool.append(enriched)

            if bool(pred.get("success", False)):
                pred_copy = dict(pred)
                pred_copy["_combo"] = combo_name
                valid_preds.append(pred_copy)
            else:
                err = _norm_text(pred.get("error")) or "No valid localization candidate."
                runtime_errors.append(f"{combo_name}: {err}")

        total_ms = (time.perf_counter() - started) * 1000.0
        if not valid_preds:
            return {
                "success": False,
                "error": "; ".join(runtime_errors) or "No engine returned a valid prediction.",
                "pred_building": "",
                "pred_corridor": "",
                "dist_est_m": None,
                "best_ref_filename": "",
                "best_inliers": 0,
                "best_avg_conf": 0.0,
                "best_similarity": 0.0,
                "confidence": 0.0,
                "used_models": 0,
                "feature_ms": feature_ms,
                "retrieval_ms": retrieval_ms,
                "match_ms": match_ms,
                "total_ms": total_ms,
                "topk_report": [],
                "candidates": [],
            }

        if len(valid_preds) == 1:
            result = self._format_single_prediction(valid_preds[0])
        else:
            result = self._fuse_predictions(valid_preds)

        ranked_topk = sorted(
            topk_pool,
            key=lambda c: (
                int(c.get("inliers", 0)),
                float(safe_float(c.get("avg_conf"), 0.0) or 0.0),
                float(safe_float(c.get("similarity"), 0.0) or 0.0),
            ),
            reverse=True,
        )

        result["feature_ms"] = feature_ms
        result["retrieval_ms"] = retrieval_ms
        result["match_ms"] = match_ms
        result["total_ms"] = total_ms
        result["topk_report"] = ranked_topk[: max(1, int(topk_report_n))]
        result["candidates"] = ranked_topk
        result["query_path"] = str(query_path)
        return result

    def _format_single_prediction(self, pred: Dict) -> Dict:
        building = _norm_text(pred.get("pred_building")) or None
        corridor = _norm_text(pred.get("pred_corridor")) or None
        estimated_position = safe_float(pred.get("dist_est_m"))
        best_ref = _norm_text(pred.get("best_ref_filename")) or None
        best_inliers = int(float(pred.get("best_inliers", 0) or 0))
        best_avg_conf = float(safe_float(pred.get("best_avg_conf"), 0.0) or 0.0)
        best_similarity = float(safe_float(pred.get("best_similarity"), 0.0) or 0.0)
        confidence = _estimate_confidence(best_inliers, best_avg_conf, best_similarity)

        clip_delta = 0.0
        if estimated_position is not None and self.scene_bound_clip:
            estimated_position, clip_delta = _clip_distance_to_scene_bounds(
                (building or "", corridor or ""),
                float(estimated_position),
                self._scene_bounds,
                self.scene_bound_margin_m,
            )
            if clip_delta > 1e-6:
                confidence = max(0.0, confidence - min(0.15, clip_delta / 8.0))

        return {
            "success": True,
            "error": "",
            "pred_building": building or "",
            "pred_corridor": corridor or "",
            "dist_est_m": estimated_position,
            "best_ref_filename": best_ref or "",
            "best_inliers": best_inliers,
            "best_avg_conf": best_avg_conf,
            "best_similarity": best_similarity,
            "confidence": confidence,
            "used_models": 1,
            "scene_consensus": 1.0,
            "clip_delta_m": clip_delta,
            "candidates": pred.get("candidates", []),
        }

    def _fuse_predictions(self, predictions: Sequence[Dict]) -> Dict:
        weighted_preds: List[Tuple[Dict, float]] = []
        scene_scores: Dict[Tuple[str, str], float] = {}

        for pred in predictions:
            weight = _prediction_weight(pred)
            weighted_preds.append((pred, weight))
            scene = (_norm_text(pred.get("pred_building")), _norm_text(pred.get("pred_corridor")))
            scene_scores[scene] = scene_scores.get(scene, 0.0) + weight

        best_scene = max(scene_scores.items(), key=lambda kv: kv[1])[0]
        selected = [
            pred
            for pred, _ in weighted_preds
            if (_norm_text(pred.get("pred_building")), _norm_text(pred.get("pred_corridor"))) == best_scene
        ]
        if not selected:
            selected = [pred for pred, _ in weighted_preds]

        d_vals: List[float] = []
        q_vals: List[float] = []
        conf_vals: List[float] = []
        for pred in selected:
            dist = safe_float(pred.get("dist_est_m"))
            if dist is None:
                continue
            d_vals.append(float(dist))
            q_vals.append(max(1e-6, float(_prediction_weight(pred))))
            conf_vals.append(
                _estimate_confidence(
                    best_inliers=float(safe_float(pred.get("best_inliers"), 0.0) or 0.0),
                    best_avg_conf=float(safe_float(pred.get("best_avg_conf"), 0.0) or 0.0),
                    best_similarity=float(safe_float(pred.get("best_similarity"), 0.0) or 0.0),
                )
            )

        if not d_vals:
            fallback = max(weighted_preds, key=lambda item: item[1])[0]
            return self._format_single_prediction(fallback)

        d_arr = np.array(d_vals, dtype=np.float64)
        q_arr = np.array(q_vals, dtype=np.float64)
        soft_w = _quality_softmax(q_arr, self.fusion_temperature)

        fused_dist = float(np.sum(soft_w * d_arr))
        if d_arr.size >= 3:
            dev = np.abs(d_arr - fused_dist)
            mad = float(np.median(dev))
            scale = max(0.35, 1.4826 * mad)
            robust = 1.0 / (1.0 + np.square(dev / max(scale, 1e-6)))
            robust_w = soft_w * (0.30 + robust)
            robust_w = robust_w / max(float(np.sum(robust_w)), 1e-6)
            fused_dist = float(np.sum(robust_w * d_arr))
        else:
            robust_w = soft_w

        if d_arr.size >= 2:
            top_idx = int(np.argmax(soft_w))
            sorted_weights = np.sort(soft_w)
            second = float(sorted_weights[-2]) if sorted_weights.size >= 2 else 0.0
            dominance = float(soft_w[top_idx] / max(second, 1e-6))
            if dominance >= self.fusion_dominance_ratio:
                fused_dist = float(0.80 * d_arr[top_idx] + 0.20 * fused_dist)

        if d_arr.size >= 2:
            lo = float(np.quantile(d_arr, 0.1))
            hi = float(np.quantile(d_arr, 0.9))
            fused_dist = float(np.clip(fused_dist, lo - 0.25, hi + 0.25))

        if self.candidate_refinement:
            refined_dist = _refine_distance_from_candidates(
                predictions=selected,
                scene=best_scene,
                baseline_distance=fused_dist,
                fusion_temperature=self.fusion_temperature,
                candidate_topk=self.candidate_topk,
            )
            if refined_dist is not None:
                fused_dist = refined_dist

        clip_delta = 0.0
        if self.scene_bound_clip:
            fused_dist, clip_delta = _clip_distance_to_scene_bounds(
                best_scene,
                fused_dist,
                self._scene_bounds,
                self.scene_bound_margin_m,
            )

        total_scene_score = float(sum(scene_scores.values()))
        scene_consensus = (
            float(scene_scores.get(best_scene, 0.0) / max(total_scene_score, 1e-6))
            if scene_scores
            else 0.0
        )

        conf_arr = np.array(conf_vals, dtype=np.float64) if conf_vals else np.array([], dtype=np.float64)
        base_conf = (
            float(np.sum(conf_arr * robust_w[: conf_arr.size]) / max(float(np.sum(robust_w[: conf_arr.size])), 1e-6))
            if conf_arr.size > 0
            else 0.0
        )
        spread = float(np.std(d_arr)) if d_arr.size >= 2 else 0.0
        agreement_bonus = float(np.exp(-spread / 6.0)) if spread > 0 else 1.0
        final_conf = float(np.clip(0.62 * base_conf + 0.28 * scene_consensus + 0.10 * agreement_bonus, 0.0, 1.0))
        if clip_delta > 1e-6:
            final_conf = max(0.0, final_conf - min(0.16, clip_delta / 10.0))

        best_ref_pred = max(selected, key=_prediction_weight)
        return {
            "success": True,
            "error": "",
            "pred_building": best_scene[0],
            "pred_corridor": best_scene[1],
            "dist_est_m": fused_dist,
            "best_ref_filename": _norm_text(best_ref_pred.get("best_ref_filename")),
            "best_inliers": int(float(best_ref_pred.get("best_inliers", 0) or 0)),
            "best_avg_conf": float(safe_float(best_ref_pred.get("best_avg_conf"), 0.0) or 0.0),
            "best_similarity": float(safe_float(best_ref_pred.get("best_similarity"), 0.0) or 0.0),
            "confidence": final_conf,
            "used_models": len(selected),
            "scene_consensus": scene_consensus,
            "clip_delta_m": clip_delta,
            "candidates": [],
        }
