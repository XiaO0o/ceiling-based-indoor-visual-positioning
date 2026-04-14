"""Locate one photo from the command line. The test scripts use localization_engine.SingleFrameLocalizer."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from tqdm import tqdm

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
    feats["kpts"] = feats["keypoints"]
    feats["desc"] = feats["descriptors"]
    return feats


def localize(
    data_root: Path,
    feature_root: Path,
    query_path: Path,
    topk: int = 5,
    method: str = "nearest",
    device: str = "cpu",
    extractor_name: str = "superpoint",
    matcher_name: str = "superglue",
) -> Dict:
    if not feature_root.exists():
        raise FileNotFoundError(
            f"feature_root not found: {feature_root}. Please run build_features.py first."
        )

    query_img = safe_imread_gray(query_path)
    if query_img is None:
        raise RuntimeError(f"Failed to read query image: {query_path}")

    extractor = create_extractor(extractor_name, device=device)
    matcher = create_matcher(matcher_name, extractor=extractor_name, device=device)

    t0 = time.perf_counter()
    query_feats = extractor.extract(query_img)
    query_global = extractor.compute_global_desc(query_feats["descriptors"])
    t1 = time.perf_counter()

    retriever = GlobalRetriever(
        data_root=data_root,
        feature_root=feature_root,
        meta_csv=feature_root / "ref_meta.csv",
    )
    retriever.load_index()
    t2 = time.perf_counter()
    effective_topk = max(1, int(topk))
    if method == "weighted":
        # Weighted distance fusion is more stable with a wider retrieval pool.
        effective_topk = max(effective_topk, 10)
    top_refs = retriever.query(query_global, topk=effective_topk)
    t3 = time.perf_counter()

    candidates: List[Dict] = []
    match_time = 0.0
    for ref_record, similarity in tqdm(top_refs, desc=f"{matcher_name} match", unit="pair"):
        if not ref_record.feature_path.exists():
            print(f"[WARN] Missing feature file: {ref_record.feature_path}")
            continue

        ref_feats = load_feature_npz(ref_record.feature_path)
        if "image_size" not in ref_feats:
            ref_img = safe_imread_gray(ref_record.ref_path)
            if ref_img is None:
                print(f"[WARN] Failed to read ref image: {ref_record.ref_path}")
                continue
            ref_feats["image_size"] = (ref_img.shape[0], ref_img.shape[1])

        t_match_start = time.perf_counter()
        stats = matcher.match(
            query_feats["keypoints"],
            query_feats["descriptors"],
            ref_feats["keypoints"],
            ref_feats["descriptors"],
            scores0=query_feats.get("scores"),
            scores1=ref_feats.get("scores"),
            image_size0=query_feats.get("image_size"),
            image_size1=ref_feats.get("image_size"),
        )
        match_time += time.perf_counter() - t_match_start

        candidates.append(
            {
                "building": ref_record.building,
                "corridor": ref_record.corridor,
                "ref_filename": ref_record.ref_filename,
                "ref_path": str(ref_record.ref_path),
                "dist_m": ref_record.dist_m,
                "similarity": similarity,
                "matches": int(stats["matches"]),
                "inliers": int(stats["inliers"]),
                "avg_conf": float(stats["avg_conf"]),
            }
        )

    if not candidates:
        raise RuntimeError("No valid candidates matched. Check feature files and query image.")

    est_topm = min(len(candidates), effective_topk if method == "weighted" else int(topk))
    result = estimate_distance(candidates, method=method, topm=max(1, est_topm))
    result["feature_ms"] = (t1 - t0) * 1000.0
    result["retrieval_ms"] = (t3 - t2) * 1000.0
    result["match_ms"] = match_time * 1000.0
    result["total_ms"] = (time.perf_counter() - t0) * 1000.0
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4-6: localize a single image")
    parser.add_argument("--data_root", required=True, help="Dataset root path")
    parser.add_argument("--feature_root", required=True, help="Feature root path")
    parser.add_argument("--query", required=True, help="Query image path")
    parser.add_argument("--topk", type=int, default=5, help="Top-K retrieval")
    parser.add_argument("--method", choices=["nearest", "weighted"], default="nearest")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--extractor",
        default="superpoint",
        choices=["superpoint", "disk", "aliked", "orb"],
        help="Feature extractor type",
    )
    parser.add_argument(
        "--matcher",
        default="superglue",
        choices=["superglue", "lightglue", "classic", "bf"],
        help="Matcher type",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = localize(
        data_root=Path(args.data_root),
        feature_root=Path(args.feature_root),
        query_path=Path(args.query),
        topk=args.topk,
        method=args.method,
        device=args.device,
        extractor_name=args.extractor,
        matcher_name=args.matcher,
    )
    print(result)


if __name__ == "__main__":
    main()
