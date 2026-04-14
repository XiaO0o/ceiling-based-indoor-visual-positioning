from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from dataset import IndoorDataset, write_ref_meta_csv
from feature_extractor import create_extractor
from utils import ensure_dir, safe_imread_gray


def build_features(
    data_root: Path,
    feature_root: Path,
    device: str = "cpu",
    batch_size: int = 8,
    extractor_name: str = "superpoint",
) -> None:
    _ = batch_size  # reserved for future batching

    dataset = IndoorDataset(data_root)
    extractor = create_extractor(extractor_name, device=device)

    ensure_dir(feature_root)
    ref_meta_csv = feature_root / "ref_meta.csv"

    for ref in tqdm(dataset.references, desc="Extracting Reference", unit="img"):
        img = safe_imread_gray(ref.ref_path)
        if img is None:
            print(f"[WARN] Failed to read: {ref.ref_path}")
            continue

        feats = extractor.extract(img)
        global_desc = extractor.compute_global_desc(feats["descriptors"])

        feature_rel = ref.rel_path.with_suffix(".npz")
        feature_path = feature_root / feature_rel
        ensure_dir(feature_path.parent)

        np.savez(
            str(feature_path),
            keypoints=feats["keypoints"],
            descriptors=feats["descriptors"],
            scores=feats.get("scores", np.ones((feats["keypoints"].shape[0],), dtype=np.float32)),
            global_desc=global_desc,
            image_size=np.array(feats["image_size"], dtype=np.int32),
        )

    write_ref_meta_csv(dataset.references, data_root, ref_meta_csv)
    print(f"Done. ref_meta.csv saved to: {ref_meta_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: build SuperPoint features")
    parser.add_argument("--data_root", required=True, help="Dataset root path")
    parser.add_argument("--feature_root", required=True, help="Feature output root")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (reserved)")
    parser.add_argument(
        "--extractor",
        default="superpoint",
        choices=["superpoint", "disk", "aliked", "orb"],
        help="Feature extractor type",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_features(
        data_root=Path(args.data_root),
        feature_root=Path(args.feature_root),
        device=args.device,
        batch_size=args.batch_size,
        extractor_name=args.extractor,
    )


if __name__ == "__main__":
    main()
