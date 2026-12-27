from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
import torch

from utils import image_to_tensor, l2_normalize

try:
    from lightglue import ALIKED, DISK, SuperPoint
    LIGHTGLUE_AVAILABLE = True
    LIGHTGLUE_ERROR = None
except Exception as exc:
    LIGHTGLUE_AVAILABLE = False
    LIGHTGLUE_ERROR = exc


class BaseExtractor:
    name: str = "base"
    descriptor_dim: int = 0

    def extract(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def compute_global_desc(self, descriptors: np.ndarray) -> np.ndarray:
        if descriptors.size == 0:
            return np.zeros((self.descriptor_dim,), dtype=np.float32)
        mean_desc = descriptors.mean(axis=0).astype(np.float32)
        return l2_normalize(mean_desc)


class SuperPointExtractor(BaseExtractor):
    name = "superpoint"
    descriptor_dim = 256

    def __init__(
        self,
        device: str = "cpu",
        max_num_keypoints: int = 1024,
        keypoint_threshold: float = 0.005,
        nms_radius: int = 4,
    ) -> None:
        if not LIGHTGLUE_AVAILABLE:
            raise ImportError("lightglue is required for SuperPoint extractor.") from LIGHTGLUE_ERROR
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, fallback to CPU.")
            device = "cpu"
        self.device = torch.device(device)
        self.model = SuperPoint(
            max_num_keypoints=max_num_keypoints,
            detection_threshold=keypoint_threshold,
            nms_radius=nms_radius,
        ).eval().to(self.device)

    @torch.no_grad()
    def extract(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        image_t = image_to_tensor(image, self.device)
        feats = self.model.extract(image_t, resize=None)  # Keep the size of the photo.
        kpts = feats["keypoints"][0].cpu().numpy().astype(np.float32)
        desc = feats["descriptors"][0].cpu().numpy().astype(np.float32)
        scores = feats["keypoint_scores"][0].cpu().numpy().astype(np.float32)
        image_size = (int(image.shape[0]), int(image.shape[1]))
        return {
            "kpts": kpts,
            "desc": desc,
            "keypoints": kpts,
            "descriptors": desc,
            "scores": scores,
            "image_size": image_size,
        }


class DiskExtractor(BaseExtractor):
    name = "disk"
    descriptor_dim = 128

    def __init__(self, device: str = "cpu", max_num_keypoints: int = 1024) -> None:
        if not LIGHTGLUE_AVAILABLE:
            raise ImportError("lightglue is required for DISK extractor.") from LIGHTGLUE_ERROR
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, fallback to CPU.")
            device = "cpu"
        self.device = torch.device(device)
        self.model = DISK(max_num_keypoints=max_num_keypoints).eval().to(self.device)

    @torch.no_grad()
    def extract(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        image_t = image_to_tensor(image, self.device)
        feats = self.model.extract(image_t)
        kpts = feats["keypoints"][0].cpu().numpy().astype(np.float32)
        desc = feats["descriptors"][0].cpu().numpy().astype(np.float32)
        score_key = "scores" if "scores" in feats else "keypoint_scores"
        if score_key in feats:
            scores = feats[score_key][0].cpu().numpy().astype(np.float32)
        else:
            scores = np.ones((kpts.shape[0],), dtype=np.float32)
        image_size = (int(image.shape[0]), int(image.shape[1]))
        return {
            "kpts": kpts,
            "desc": desc,
            "keypoints": kpts,
            "descriptors": desc,
            "scores": scores,
            "image_size": image_size,
        }


class AlikedExtractor(BaseExtractor):
    name = "aliked"
    descriptor_dim = 128

    def __init__(self, device: str = "cpu", max_num_keypoints: int = 1024) -> None:
        if not LIGHTGLUE_AVAILABLE:
            raise ImportError("lightglue is required for ALIKED extractor.") from LIGHTGLUE_ERROR
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, fallback to CPU.")
            device = "cpu"
        self.device = torch.device(device)
        self.model = ALIKED(max_num_keypoints=max_num_keypoints).eval().to(self.device)

    @torch.no_grad()
    def extract(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        image_t = image_to_tensor(image, self.device)
        feats = self.model.extract(image_t)
        kpts = feats["keypoints"][0].cpu().numpy().astype(np.float32)
        desc = feats["descriptors"][0].cpu().numpy().astype(np.float32)
        score_key = "scores" if "scores" in feats else "keypoint_scores"
        if score_key in feats:
            scores = feats[score_key][0].cpu().numpy().astype(np.float32)
        else:
            scores = np.ones((kpts.shape[0],), dtype=np.float32)
        image_size = (int(image.shape[0]), int(image.shape[1]))
        return {
            "kpts": kpts,
            "desc": desc,
            "keypoints": kpts,
            "descriptors": desc,
            "scores": scores,
            "image_size": image_size,
        }


class OrbExtractor(BaseExtractor):
    name = "orb"
    descriptor_dim = 32

    def __init__(self, max_num_keypoints: int = 1024) -> None:
        self.orb = cv2.ORB_create(nfeatures=max_num_keypoints)

    def extract(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kps, desc = self.orb.detectAndCompute(image, None)
        if desc is None:
            kpts = np.zeros((0, 2), dtype=np.float32)
            desc = np.zeros((0, self.descriptor_dim), dtype=np.uint8)
            scores = np.zeros((0,), dtype=np.float32)
        else:
            kpts = np.array([[kp.pt[0], kp.pt[1]] for kp in kps], dtype=np.float32)
            scores = np.array([kp.response for kp in kps], dtype=np.float32)
        image_size = (int(image.shape[0]), int(image.shape[1]))
        return {
            "kpts": kpts,
            "desc": desc,
            "keypoints": kpts,
            "descriptors": desc,
            "scores": scores,
            "image_size": image_size,
        }


def create_extractor(name: str, device: str = "cpu") -> BaseExtractor:
    name = name.lower()
    if name == "superpoint":
        return SuperPointExtractor(device=device)
    if name == "disk":
        return DiskExtractor(device=device)
    if name == "aliked":
        return AlikedExtractor(device=device)
    if name == "orb":
        return OrbExtractor()
    raise ValueError(f"Unknown extractor: {name}")
