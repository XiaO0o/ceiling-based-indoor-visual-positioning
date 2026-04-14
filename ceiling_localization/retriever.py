from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from utils import l2_normalize, resolve_path


@dataclass
class RefRecord:
    building: str
    corridor: str
    ref_filename: str
    ref_path: Path
    idx: int
    dist_m: float
    feature_path: Path


class GlobalRetriever:
    def __init__(self, data_root: Path, feature_root: Path, meta_csv: Path) -> None:
        self.data_root = Path(data_root)
        self.feature_root = Path(feature_root)
        self.meta_csv = Path(meta_csv)
        self.records: List[RefRecord] = []
        self.global_descs: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def load_index(self) -> None:
        if not self.meta_csv.exists():
            raise FileNotFoundError(
                f"ref_meta.csv not found: {self.meta_csv}. Please run build_features.py first."
            )

        records: List[RefRecord] = []
        descs: List[np.ndarray] = []

        with self.meta_csv.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ref_path = resolve_path(self.data_root, row["ref_path"])
                feature_path = resolve_path(self.feature_root, row["feature_path"])
                if not feature_path.exists():
                    continue
                try:
                    npz = np.load(str(feature_path), allow_pickle=False)
                    global_desc = npz["global_desc"].astype(np.float32)
                    global_desc = l2_normalize(global_desc)
                except Exception:
                    continue

                record = RefRecord(
                    building=row["building"],
                    corridor=row["corridor"],
                    ref_filename=row["ref_filename"],
                    ref_path=ref_path,
                    idx=int(row["idx"]),
                    dist_m=float(row["dist_m"]),
                    feature_path=feature_path,
                )
                records.append(record)
                descs.append(global_desc)

        if not records:
            raise RuntimeError("No valid reference records loaded. Check feature files.")

        self.records = records
        self.global_descs = np.stack(descs, axis=0)

    def query(self, query_global_desc: np.ndarray, topk: int = 5) -> List[Tuple[RefRecord, float]]:
        if self.global_descs.size == 0:
            raise RuntimeError("Global index is empty. Call load_index() first.")
        query_global_desc = l2_normalize(query_global_desc.astype(np.float32))
        sims = self.global_descs @ query_global_desc
        topk = min(topk, sims.shape[0])
        idxs = np.argsort(-sims)[:topk]
        return [(self.records[i], float(sims[i])) for i in idxs]
