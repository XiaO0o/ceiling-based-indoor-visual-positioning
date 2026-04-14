from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Combo:
    extractor: str
    matcher: str

    @property
    def name(self) -> str:
        return f"{self.extractor}+{self.matcher}"


def safe_float(v: object, default: Optional[float] = None) -> Optional[float]:
    try:
        if v is None:
            return default
        s = str(v).strip()
        if not s:
            return default
        return float(s)
    except Exception:
        return default


def safe_int(v: object, default: int = 0) -> int:
    try:
        if v is None:
            return default
        s = str(v).strip()
        if not s:
            return default
        return int(float(s))
    except Exception:
        return default


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader]


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if rows:
            fieldnames = list(rows[0].keys())
        else:
            fieldnames = []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def default_combinations() -> List[Combo]:
    return [
        Combo("superpoint", "lightglue"),
        Combo("aliked", "lightglue"),
        Combo("disk", "lightglue"),
        Combo("orb", "classic"),
    ]


def parse_combinations(spec: str) -> List[Combo]:
    spec = (spec or "").strip()
    if not spec:
        return default_combinations()

    combos: List[Combo] = []
    for token in spec.split(","):
        item = token.strip()
        if not item:
            continue
        if "+" in item:
            extractor, matcher = item.split("+", 1)
        elif ":" in item:
            extractor, matcher = item.split(":", 1)
        else:
            raise ValueError(
                f"Invalid combo token: {item}. Use format like superpoint+lightglue,orb+classic"
            )
        combos.append(Combo(extractor.strip().lower(), matcher.strip().lower()))
    if not combos:
        raise ValueError("No valid combinations parsed from --combos.")
    return combos


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def resolve_reference_path(data_root: Path, building: str, corridor: str, image_name: str) -> Path:
    p = data_root / building / corridor / "Reference" / image_name
    return p


def resolve_test_path(data_root: Path, building: str, corridor: str, image_name: str) -> Path:
    p = data_root / building / corridor / "Test" / image_name
    return p


def _find_by_name(root: Path, filename: str) -> Optional[Path]:
    if not root.exists():
        return None
    for p in root.rglob(filename):
        if _is_image(p):
            return p
    return None


def resolve_sequence_frame_path(
    data_root: Path,
    building: str,
    corridor: str,
    frame_name: str,
) -> Path:
    seq_root = data_root / building / corridor / "SequenceFrames"
    p = seq_root / frame_name
    if p.exists():
        return p
    hit = _find_by_name(seq_root, frame_name)
    if hit is not None:
        return hit
    return p


def parse_frame_index(name: str, fallback: int) -> int:
    m = re.search(r"(\d+)(?=\.[^.]+$)", name)
    if m:
        return safe_int(m.group(1), fallback)
    return fallback


def list_image_files(root: Path) -> List[Path]:
    if not root.exists():
        return []
    out: List[Path] = []
    for p in root.rglob("*"):
        if _is_image(p):
            out.append(p)
    out.sort(key=lambda x: str(x))
    return out


def group_sequence_rows(rows: Iterable[Dict[str, str]]) -> Dict[Tuple[str, str, str, str], List[Dict[str, str]]]:
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, str]]] = {}
    for row in rows:
        seq_id = (row.get("sequence_id") or row.get("seq_id") or "").strip()
        if not seq_id:
            continue
        building = (row.get("building") or "").strip()
        corridor = (row.get("corridor_id") or row.get("corridor") or "").strip()
        seq_type = (row.get("sequence_type") or "").strip().lower()
        key = (building, corridor, seq_id, seq_type)
        groups.setdefault(key, []).append(row)
    return groups


def resolve_sequence_frames(
    data_root: Path,
    building: str,
    corridor: str,
    sequence_id: str,
    rows: Sequence[Dict[str, str]],
) -> List[Dict]:
    seq_root = data_root / building / corridor / "SequenceFrames"
    by_name = [r for r in rows if (r.get("frame_name") or "").strip()]
    frames: List[Dict] = []

    if by_name:
        by_name = sorted(by_name, key=lambda r: safe_int(r.get("frame_index"), 1_000_000))
        for i, row in enumerate(by_name, start=1):
            frame_name = (row.get("frame_name") or "").strip()
            frame_idx = safe_int(row.get("frame_index"), i)
            frame_path = resolve_sequence_frame_path(data_root, building, corridor, frame_name)
            frames.append(
                {
                    "frame_index": frame_idx,
                    "frame_name": frame_name,
                    "frame_path": frame_path,
                    "start_m": safe_float(row.get("start_m")),
                    "end_m": safe_float(row.get("end_m")),
                    "capture_device": (row.get("capture_device") or "").strip(),
                }
            )
        return frames

    # PF rows in Ceiling Localization may not enumerate frame_name; in that case, use SequenceFrames/<sequence_id> first.
    seq_sub = seq_root / sequence_id
    files = list_image_files(seq_sub) if seq_sub.exists() else []
    if not files:
        sid = sequence_id.lower()
        files = [
            p
            for p in list_image_files(seq_root)
            if sid in p.name.lower() or sid in str(p.parent).lower()
        ]
    if not files and sequence_id.lower().startswith("pf"):
        files = [p for p in list_image_files(seq_root) if "pf" in p.name.lower()]

    files = sorted(files, key=lambda p: (parse_frame_index(p.name, 0), str(p)))
    start_m = safe_float(rows[0].get("start_m")) if rows else None
    end_m = safe_float(rows[0].get("end_m")) if rows else None
    capture_device = (rows[0].get("capture_device") or "").strip() if rows else ""
    for i, p in enumerate(files, start=1):
        frames.append(
            {
                "frame_index": i,
                "frame_name": p.name,
                "frame_path": p,
                "start_m": start_m,
                "end_m": end_m,
                "capture_device": capture_device,
            }
        )
    return frames


def linear_interp_distance(frame_idx_1based: int, n_frames: int, start_m: Optional[float], end_m: Optional[float]) -> Optional[float]:
    if start_m is None or end_m is None:
        return None
    if n_frames <= 1:
        return float(start_m)
    t = (frame_idx_1based - 1) / float(max(n_frames - 1, 1))
    return float(start_m + t * (end_m - start_m))


def sequence_center_distance(start_m: Optional[float], end_m: Optional[float]) -> Optional[float]:
    if start_m is None or end_m is None:
        return None
    return 0.5 * (float(start_m) + float(end_m))


def compute_corridor_precision_recall_f1(rows: Sequence[Dict]) -> Tuple[float, float, float]:
    labels = sorted(
        {
            str(r.get("gt_corridor", ""))
            for r in rows
            if str(r.get("gt_corridor", "")).strip()
        }
    )
    if not labels:
        return 0.0, 0.0, 0.0

    ps: List[float] = []
    rs: List[float] = []
    f1s: List[float] = []
    for c in labels:
        tp = sum(1 for r in rows if r.get("gt_corridor") == c and r.get("pred_corridor") == c)
        fp = sum(1 for r in rows if r.get("gt_corridor") != c and r.get("pred_corridor") == c)
        fn = sum(1 for r in rows if r.get("gt_corridor") == c and r.get("pred_corridor") != c)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * rc / (p + rc)) if (p + rc) > 0 else 0.0
        ps.append(p)
        rs.append(rc)
        f1s.append(f1)
    return float(np.mean(ps)), float(np.mean(rs)), float(np.mean(f1s))


def summarize_eval_rows(rows: Sequence[Dict]) -> Dict[str, float]:
    n = len(rows)
    if n == 0:
        return {
            "count": 0,
            "acc_building": 0.0,
            "acc_corridor": 0.0,
            "precision_corridor": 0.0,
            "recall_corridor": 0.0,
            "f1_corridor": 0.0,
            "mae": 0.0,
            "medae": 0.0,
            "total_ms_mean": 0.0,
            "total_ms_median": 0.0,
            "match_ms_mean": 0.0,
            "match_ms_median": 0.0,
        }

    acc_b = sum(1 for r in rows if int(r.get("correct_building", 0)) == 1) / n
    acc_c = sum(1 for r in rows if int(r.get("correct_corridor", 0)) == 1) / n
    p, rc, f1 = compute_corridor_precision_recall_f1(rows)

    errs: List[float] = []
    total_ms: List[float] = []
    match_ms: List[float] = []
    for r in rows:
        err = safe_float(r.get("abs_err_m"))
        if err is None:
            err = safe_float(r.get("abs_error_m"))
        if err is not None:
            errs.append(float(err))

        tms = safe_float(r.get("total_ms"))
        if tms is None:
            tms = safe_float(r.get("processing_latency_ms"))
        if tms is not None:
            total_ms.append(float(tms))

        mms = safe_float(r.get("match_ms"))
        if mms is None:
            mms = safe_float(r.get("match_latency_ms"))
        if mms is not None:
            match_ms.append(float(mms))

    return {
        "count": n,
        "acc_building": float(acc_b),
        "acc_corridor": float(acc_c),
        "precision_corridor": float(p),
        "recall_corridor": float(rc),
        "f1_corridor": float(f1),
        "mae": float(np.mean(errs)) if errs else 0.0,
        "medae": float(np.median(errs)) if errs else 0.0,
        "total_ms_mean": float(np.mean(total_ms)) if total_ms else 0.0,
        "total_ms_median": float(np.median(total_ms)) if total_ms else 0.0,
        "match_ms_mean": float(np.mean(match_ms)) if match_ms else 0.0,
        "match_ms_median": float(np.median(match_ms)) if match_ms else 0.0,
    }


def majority_vote_scene(rows: Sequence[Dict]) -> Tuple[str, str]:
    votes: Dict[Tuple[str, str], int] = {}
    for r in rows:
        b = str(r.get("pred_building", ""))
        c = str(r.get("pred_corridor", ""))
        votes[(b, c)] = votes.get((b, c), 0) + 1
    if not votes:
        return "", ""
    return max(votes.items(), key=lambda kv: kv[1])[0]


def confidence_weight(rows: Sequence[Dict]) -> np.ndarray:
    w = np.array(
        [
            max(0.0, float(r.get("best_inliers", 0.0))) * (0.2 + max(0.0, float(r.get("best_avg_conf", 0.0))))
            for r in rows
        ],
        dtype=np.float32,
    )
    if float(w.sum()) <= 0:
        w = np.array([1.0 for _ in rows], dtype=np.float32)
    return w
