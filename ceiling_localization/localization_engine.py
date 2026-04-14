from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from scene_aware_distance_estimator import estimate_distance
from feature_extractor import create_extractor
from matcher import create_matcher
from retriever import GlobalRetriever
from utils import safe_imread_gray


def load_feature_npz(path: Path) -> Dict[str, np.ndarray]:
    npz = np.load(str(path), allow_pickle=False)
    feats = {
        "keypoints": npz["keypoints"].astype(np.float32),
        "descriptors": npz["descriptors"],
        "scores": npz["scores"].astype(np.float32) if "scores" in npz else None,
    }
    if "image_size" in npz:
        image_size = npz["image_size"].astype(np.int32).tolist()
        feats["image_size"] = (int(image_size[0]), int(image_size[1]))
    return feats


class SingleFrameLocalizer:
    def __init__(
        self,
        data_root: Path,
        feature_root: Path,
        extractor_name: str,
        matcher_name: str,
        device: str = "cpu",
        topk: int = 5,
        method: str = "weighted",
    ) -> None:
        self.data_root = Path(data_root)
        self.feature_root = Path(feature_root)
        self.extractor_name = extractor_name
        self.matcher_name = matcher_name
        self.device = device
        self.topk = int(topk)
        self.method = method

        if not self.feature_root.exists():
            raise FileNotFoundError(f"feature_root not found: {self.feature_root}")
        meta_csv = self.feature_root / "ref_meta.csv"
        if not meta_csv.exists():
            raise FileNotFoundError(
                f"Missing {meta_csv}. Run build_features.py for extractor={extractor_name} first."
            )

        self.extractor = create_extractor(extractor_name, device=device)
        self.matcher = create_matcher(matcher_name, extractor=extractor_name, device=device)
        self.retriever = GlobalRetriever(
            data_root=self.data_root,
            feature_root=self.feature_root,
            meta_csv=meta_csv,
        )
        self.retriever.load_index()

    def localize_path(self, query_path: Path, topk_report_n: int = 5) -> Dict:
        img = safe_imread_gray(query_path)
        if img is None:
            return {
                "success": False,
                "error": f"Failed to read query image: {query_path}",
                "query_path": str(query_path),
                "pred_building": "",
                "pred_corridor": "",
                "dist_est_m": None,
                "best_ref_filename": "",
                "best_inliers": 0,
                "best_avg_conf": 0.0,
                "best_similarity": 0.0,
                "feature_ms": 0.0,
                "retrieval_ms": 0.0,
                "match_ms": 0.0,
                "total_ms": 0.0,
                "topk_report": [],
                "candidates": [],
            }
        out = self.localize_image(img, topk_report_n=topk_report_n)
        out["query_path"] = str(query_path)
        return out

    def localize_image(self, query_img: np.ndarray, topk_report_n: int = 5) -> Dict:
        t0 = time.perf_counter()
        q_feats = self.extractor.extract(query_img)
        q_global = self.extractor.compute_global_desc(q_feats["descriptors"])
        t1 = time.perf_counter()

        effective_topk = max(1, self.topk)
        if self.method == "weighted":
            # Weighted distance fusion is more stable with a wider retrieval pool.
            effective_topk = max(effective_topk, 10)
        top_refs = self.retriever.query(q_global, topk=effective_topk)
        t2 = time.perf_counter()

        candidates: List[Dict] = []
        match_time = 0.0
        for ref_record, similarity in top_refs:
            if not ref_record.feature_path.exists():
                continue
            ref_feats = load_feature_npz(ref_record.feature_path)
            if "image_size" not in ref_feats:
                ref_img = safe_imread_gray(ref_record.ref_path)
                if ref_img is None:
                    continue
                ref_feats["image_size"] = (ref_img.shape[0], ref_img.shape[1])

            t_match = time.perf_counter()
            stats = self.matcher.match(
                q_feats["keypoints"],
                q_feats["descriptors"],
                ref_feats["keypoints"],
                ref_feats["descriptors"],
                scores0=q_feats.get("scores"),
                scores1=ref_feats.get("scores"),
                image_size0=q_feats.get("image_size"),
                image_size1=ref_feats.get("image_size"),
            )
            match_time += time.perf_counter() - t_match

            candidates.append(
                {
                    "building": ref_record.building,
                    "corridor": ref_record.corridor,
                    "ref_filename": ref_record.ref_filename,
                    "ref_path": str(ref_record.ref_path),
                    "dist_m": float(ref_record.dist_m),
                    "similarity": float(similarity),
                    "matches": int(stats["matches"]),
                    "inliers": int(stats["inliers"]),
                    "avg_conf": float(stats["avg_conf"]),
                }
            )

        if not candidates:
            return {
                "success": False,
                "error": "No valid candidates matched.",
                "pred_building": "",
                "pred_corridor": "",
                "dist_est_m": None,
                "best_ref_filename": "",
                "best_inliers": 0,
                "best_avg_conf": 0.0,
                "best_similarity": 0.0,
                "feature_ms": (t1 - t0) * 1000.0,
                "retrieval_ms": (t2 - t1) * 1000.0,
                "match_ms": match_time * 1000.0,
                "total_ms": (time.perf_counter() - t0) * 1000.0,
                "topk_report": [],
                "candidates": [],
            }

        est_topm = min(len(candidates), effective_topk if self.method == "weighted" else self.topk)
        result = estimate_distance(candidates, method=self.method, topm=max(1, est_topm))
        best_ref = str(result.get("best_ref_filename", ""))
        best_avg_conf = 0.0
        best_similarity = 0.0
        for c in candidates:
            if c.get("ref_filename") == best_ref:
                best_avg_conf = float(c.get("avg_conf", 0.0))
                best_similarity = float(c.get("similarity", 0.0))
                break

        ranked = sorted(
            candidates,
            key=lambda c: (c.get("inliers", 0), c.get("avg_conf", 0.0), c.get("similarity", 0.0)),
            reverse=True,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        dist_est = result.get("dist_est_m")
        return {
            "success": True,
            "error": "",
            "pred_building": str(result.get("building", "")),
            "pred_corridor": str(result.get("corridor", "")),
            "dist_est_m": float(dist_est) if dist_est is not None else None,
            "best_ref_filename": best_ref,
            "best_inliers": int(result.get("best_inliers", 0)),
            "best_avg_conf": float(best_avg_conf),
            "best_similarity": float(best_similarity),
            "feature_ms": (t1 - t0) * 1000.0,
            "retrieval_ms": (t2 - t1) * 1000.0,
            "match_ms": match_time * 1000.0,
            "total_ms": total_ms,
            "topk_report": ranked[: max(1, int(topk_report_n))],
            "candidates": ranked,
        }
