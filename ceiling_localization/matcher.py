from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np
import torch

from hf_utils import load_state_dict, resolve_hf_weight_file, strip_prefix_if_present
from models import SuperGlue

try:
    from lightglue import LightGlue
    LIGHTGLUE_AVAILABLE = True
    LIGHTGLUE_ERROR = None
except Exception as exc:
    LIGHTGLUE_AVAILABLE = False
    LIGHTGLUE_ERROR = exc


class BaseMatcher:
    def match(
        self,
        kpts0: np.ndarray,
        desc0: np.ndarray,
        kpts1: np.ndarray,
        desc1: np.ndarray,
        scores0: Optional[np.ndarray] = None,
        scores1: Optional[np.ndarray] = None,
        image_size0: Optional[tuple[int, int]] = None,
        image_size1: Optional[tuple[int, int]] = None,
        **kwargs,
    ) -> Dict[str, float]:
        raise NotImplementedError


class SuperGlueMatcher(BaseMatcher):
    def __init__(self, device: str = "cpu", ransac_thresh: float = 5.0) -> None:
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, fallback to CPU.")
            device = "cpu"
        self.device = torch.device(device)
        self.ransac_thresh = ransac_thresh

        self.model = SuperGlue({"weights": "indoor"})
        weight_path = resolve_hf_weight_file(
            "magic-leap-community/superglue_indoor",
            preferred=[
                "superglue_indoor.pth",
                "superglue_indoor.pt",
                "pytorch_model.bin",
                "model.safetensors",
            ],
        )
        state = load_state_dict(weight_path)
        state = strip_prefix_if_present(state, ["superglue."])
        state = strip_prefix_if_present(state, ["model.", "module.", "net."])
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            print(f"[SuperGlue] Missing keys: {missing}")
        if unexpected:
            print(f"[SuperGlue] Unexpected keys: {unexpected}")

        self.model.to(self.device).eval()

    @torch.no_grad()
    def match(
        self,
        kpts0: np.ndarray,
        desc0: np.ndarray,
        kpts1: np.ndarray,
        desc1: np.ndarray,
        scores0: Optional[np.ndarray] = None,
        scores1: Optional[np.ndarray] = None,
        image_size0: Optional[tuple[int, int]] = None,
        image_size1: Optional[tuple[int, int]] = None,
        **kwargs,
    ) -> Dict[str, float]:
        if desc0.size == 0 or desc1.size == 0 or kpts0.size == 0 or kpts1.size == 0:
            return {"matches": 0, "inliers": 0, "avg_conf": 0.0}

        desc0 = self._pad_or_trunc(desc0, 256)
        desc1 = self._pad_or_trunc(desc1, 256)

        scores0 = scores0 if scores0 is not None else np.ones((kpts0.shape[0],), dtype=np.float32)
        scores1 = scores1 if scores1 is not None else np.ones((kpts1.shape[0],), dtype=np.float32)
        if image_size0 is None or image_size1 is None:
            raise ValueError("SuperGlue requires image_size0 and image_size1.")

        q_kpts_t = torch.from_numpy(kpts0).unsqueeze(0).to(self.device)
        r_kpts_t = torch.from_numpy(kpts1).unsqueeze(0).to(self.device)
        q_desc_t = torch.from_numpy(desc0.astype(np.float32)).t().unsqueeze(0).to(self.device)
        r_desc_t = torch.from_numpy(desc1.astype(np.float32)).t().unsqueeze(0).to(self.device)
        q_scores_t = torch.from_numpy(scores0).unsqueeze(0).to(self.device)
        r_scores_t = torch.from_numpy(scores1).unsqueeze(0).to(self.device)

        data = {
            "keypoints0": q_kpts_t,
            "keypoints1": r_kpts_t,
            "descriptors0": q_desc_t,
            "descriptors1": r_desc_t,
            "scores0": q_scores_t,
            "scores1": r_scores_t,
            "image0_size": image_size0,
            "image1_size": image_size1,
        }

        pred = self.model(data)
        matches0 = pred["matches0"][0].detach().cpu().numpy()
        mscores0 = pred["matching_scores0"][0].detach().cpu().numpy()

        valid = matches0 > -1
        if not np.any(valid):
            return {"matches": 0, "inliers": 0, "avg_conf": 0.0}

        mkpts0 = kpts0[valid]
        mkpts1 = kpts1[matches0[valid]]
        match_scores = mscores0[valid]

        matches_count = int(mkpts0.shape[0])
        avg_conf = float(match_scores.mean()) if matches_count > 0 else 0.0

        inliers_count = 0
        if matches_count >= 4:
            _, mask = cv2.findHomography(
                mkpts0, mkpts1, cv2.RANSAC, ransacReprojThreshold=self.ransac_thresh
            )
            if mask is not None:
                mask = mask.ravel().astype(bool)
                inliers_count = int(mask.sum())
                if inliers_count > 0:
                    avg_conf = float(match_scores[mask].mean())

        return {"matches": matches_count, "inliers": inliers_count, "avg_conf": avg_conf}

    @staticmethod
    def _pad_or_trunc(desc: np.ndarray, dim: int) -> np.ndarray:
        if desc.shape[1] == dim:
            return desc
        if desc.shape[1] > dim:
            return desc[:, :dim]
        pad = np.zeros((desc.shape[0], dim - desc.shape[1]), dtype=desc.dtype)
        return np.concatenate([desc, pad], axis=1)


class LightGlueMatcher(BaseMatcher):
    def __init__(self, features: str, device: str = "cpu", ransac_thresh: float = 5.0) -> None:
        if not LIGHTGLUE_AVAILABLE:
            raise ImportError("lightglue is required for LightGlue matcher.") from LIGHTGLUE_ERROR
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, fallback to CPU.")
            device = "cpu"
        self.device = torch.device(device)
        self.ransac_thresh = ransac_thresh
        self.features = features
        self.model = LightGlue(features=features).eval().to(self.device)

    @torch.no_grad()
    def match(
        self,
        kpts0: np.ndarray,
        desc0: np.ndarray,
        kpts1: np.ndarray,
        desc1: np.ndarray,
        scores0: Optional[np.ndarray] = None,
        scores1: Optional[np.ndarray] = None,
        image_size0: Optional[tuple[int, int]] = None,
        image_size1: Optional[tuple[int, int]] = None,
        **kwargs,
    ) -> Dict[str, float]:
        if desc0.size == 0 or desc1.size == 0 or kpts0.size == 0 or kpts1.size == 0:
            return {"matches": 0, "inliers": 0, "avg_conf": 0.0}

        scores0 = scores0 if scores0 is not None else np.ones((kpts0.shape[0],), dtype=np.float32)
        scores1 = scores1 if scores1 is not None else np.ones((kpts1.shape[0],), dtype=np.float32)
        if image_size0 is None or image_size1 is None:
            raise ValueError("LightGlue requires image_size0 and image_size1.")

        q_kpts_t = torch.from_numpy(kpts0).unsqueeze(0).to(self.device)
        r_kpts_t = torch.from_numpy(kpts1).unsqueeze(0).to(self.device)
        q_desc_t = torch.from_numpy(desc0).unsqueeze(0).to(self.device)
        r_desc_t = torch.from_numpy(desc1).unsqueeze(0).to(self.device)
        q_scores_t = torch.from_numpy(scores0).unsqueeze(0).to(self.device)
        r_scores_t = torch.from_numpy(scores1).unsqueeze(0).to(self.device)

        size0_t = torch.tensor(image_size0, device=self.device, dtype=q_kpts_t.dtype).unsqueeze(0)
        size1_t = torch.tensor(image_size1, device=self.device, dtype=r_kpts_t.dtype).unsqueeze(0)

        data = {
            "image0": {
                "keypoints": q_kpts_t,
                "descriptors": q_desc_t,
                "image_size": size0_t,
                "scores": q_scores_t,
            },
            "image1": {
                "keypoints": r_kpts_t,
                "descriptors": r_desc_t,
                "image_size": size1_t,
                "scores": r_scores_t,
            },
        }

        pred = self.model(data)
        matches0 = pred["matches0"][0].detach().cpu().numpy()
        mscores0 = pred["matching_scores0"][0].detach().cpu().numpy()

        valid = matches0 > -1
        if not np.any(valid):
            return {"matches": 0, "inliers": 0, "avg_conf": 0.0}

        mkpts0 = kpts0[valid]
        mkpts1 = kpts1[matches0[valid]]
        match_scores = mscores0[valid]

        matches_count = int(mkpts0.shape[0])
        avg_conf = float(match_scores.mean()) if matches_count > 0 else 0.0

        inliers_count = 0
        if matches_count >= 4:
            _, mask = cv2.findHomography(
                mkpts0, mkpts1, cv2.RANSAC, ransacReprojThreshold=self.ransac_thresh
            )
            if mask is not None:
                mask = mask.ravel().astype(bool)
                inliers_count = int(mask.sum())
                if inliers_count > 0:
                    avg_conf = float(match_scores[mask].mean())

        return {"matches": matches_count, "inliers": inliers_count, "avg_conf": avg_conf}


class ClassicMatcher(BaseMatcher):
    def __init__(self, ransac_thresh: float = 5.0, ratio_thresh: float = 0.75) -> None:
        self.ransac_thresh = ransac_thresh
        self.ratio_thresh = ratio_thresh

    def match(
        self,
        kpts0: np.ndarray,
        desc0: np.ndarray,
        kpts1: np.ndarray,
        desc1: np.ndarray,
        scores0: Optional[np.ndarray] = None,
        scores1: Optional[np.ndarray] = None,
        image_size0: Optional[tuple[int, int]] = None,
        image_size1: Optional[tuple[int, int]] = None,
        **kwargs,
    ) -> Dict[str, float]:
        if desc0.size == 0 or desc1.size == 0 or kpts0.size == 0 or kpts1.size == 0:
            return {"matches": 0, "inliers": 0, "avg_conf": 0.0}

        if desc0.dtype == np.uint8 or desc1.dtype == np.uint8:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        knn = matcher.knnMatch(desc0, desc1, k=2)
        good = []
        dists = []
        for pair in knn:
            if len(pair) != 2:
                continue
            m, n = pair
            if m.distance < self.ratio_thresh * n.distance:
                good.append(m)
                dists.append(m.distance)

        if not good:
            return {"matches": 0, "inliers": 0, "avg_conf": 0.0}

        mkpts0 = kpts0[[m.queryIdx for m in good]]
        mkpts1 = kpts1[[m.trainIdx for m in good]]
        matches_count = int(mkpts0.shape[0])
        mean_dist = float(np.mean(dists)) if dists else 1e9
        avg_conf = float(1.0 / (1.0 + mean_dist))

        inliers_count = 0
        if matches_count >= 4:
            _, mask = cv2.findHomography(
                mkpts0, mkpts1, cv2.RANSAC, ransacReprojThreshold=self.ransac_thresh
            )
            if mask is not None:
                inliers_count = int(mask.ravel().astype(bool).sum())

        return {"matches": matches_count, "inliers": inliers_count, "avg_conf": avg_conf}




def create_matcher(
    name: str,
    extractor: str,
    device: str = "cpu",
    ransac_thresh: float = 5.0,
) -> BaseMatcher:
    name = name.lower()
    extractor = extractor.lower()
    if name == "superglue":
        return SuperGlueMatcher(device=device, ransac_thresh=ransac_thresh)
    if name == "lightglue":
        if not LIGHTGLUE_AVAILABLE:
            if extractor in {"disk", "aliked"}:
                print("[WARN] LightGlue not available, fallback to SuperGlue for disk/aliked.")
                return SuperGlueMatcher(device=device, ransac_thresh=ransac_thresh)
            raise ImportError("lightglue is required for LightGlue matcher.") from LIGHTGLUE_ERROR
        if extractor not in {"superpoint", "disk", "aliked"}:
            raise ValueError(f"LightGlue does not support extractor: {extractor}")
        return LightGlueMatcher(features=extractor, device=device, ransac_thresh=ransac_thresh)
    if name in {"classic", "bf"}:
        return ClassicMatcher(ransac_thresh=ransac_thresh)
    raise ValueError(f"Unknown matcher: {name}")
