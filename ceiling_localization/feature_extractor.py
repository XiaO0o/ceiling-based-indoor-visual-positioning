from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from hf_utils import load_state_dict, resolve_hf_weight_file, strip_prefix_if_present
from models import SuperPoint
from utils import image_to_tensor, l2_normalize

try:
    from lightglue import ALIKED, DISK
    LIGHTGLUE_AVAILABLE = True
    LIGHTGLUE_ERROR = None
except Exception as exc:
    LIGHTGLUE_AVAILABLE = False
    LIGHTGLUE_ERROR = exc



def _looks_like_hf_state(state: dict) -> bool:
    return any(k.startswith("encoder.conv_blocks.0.conv_a") for k in state.keys())


def _remap_hf_superpoint_state(state: dict) -> dict:
    mapping = {}
    block_map = {
        0: ("conv1a", "conv1b"),
        1: ("conv2a", "conv2b"),
        2: ("conv3a", "conv3b"),
        3: ("conv4a", "conv4b"),
    }
    for i, (a, b) in block_map.items():
        for suffix in ("weight", "bias"):
            mapping[f"encoder.conv_blocks.{i}.conv_a.{suffix}"] = f"{a}.{suffix}"
            mapping[f"encoder.conv_blocks.{i}.conv_b.{suffix}"] = f"{b}.{suffix}"

    for suffix in ("weight", "bias"):
        mapping[f"keypoint_decoder.conv_score_a.{suffix}"] = f"convPa.{suffix}"
        mapping[f"keypoint_decoder.conv_score_b.{suffix}"] = f"convPb.{suffix}"
        mapping[f"descriptor_decoder.conv_descriptor_a.{suffix}"] = f"convDa.{suffix}"
        mapping[f"descriptor_decoder.conv_descriptor_b.{suffix}"] = f"convDb.{suffix}"

    remapped = {}
    for k, v in state.items():
        if k in mapping:
            remapped[mapping[k]] = v
    return remapped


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
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, fallback to CPU.")
            device = "cpu"
        self.device = torch.device(device)

        self.model = SuperPoint(
            nms_radius=nms_radius,
            keypoint_threshold=keypoint_threshold,
            max_num_keypoints=max_num_keypoints,
        )
        weight_path = resolve_hf_weight_file(
            "magic-leap-community/superpoint",
            preferred=[
                "superpoint_v1.pth",
                "superpoint.pth",
                "superpoint_v1.pt",
                "superpoint.pt",
                "pytorch_model.bin",
                "model.safetensors",
            ],
        )
        state = load_state_dict(weight_path)
        state = strip_prefix_if_present(state, ["superpoint."])
        state = strip_prefix_if_present(state, ["net.", "model.", "module."])

        if _looks_like_hf_state(state):
            remapped_state = _remap_hf_superpoint_state(state)
            if remapped_state:
                state = remapped_state

        missing, unexpected = self.model.net.load_state_dict(state, strict=False)
        if missing:
            print(f"[SuperPoint] Missing keys: {missing}")
        if unexpected:
            print(f"[SuperPoint] Unexpected keys: {unexpected}")

        self.model.to(self.device).eval()

    @torch.no_grad()
    def extract(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        image_t = image_to_tensor(image, self.device)
        feats = self.model.extract(image_t)

        kpts = feats["keypoints"][0].cpu().numpy().astype(np.float32)
        desc = feats["descriptors"][0].permute(1, 0).cpu().numpy().astype(np.float32)
        scores = feats["scores"][0].cpu().numpy().astype(np.float32)
        image_size = tuple(int(x) for x in feats["image_size"].tolist())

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
