from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


REF_PATTERN = re.compile(r"^(?P<bld>[A-Z]+)_(?P<corr>C\d+)_ref_(?P<idx>\d+)\.jpe?g$", re.IGNORECASE)
TEST_PATTERN = re.compile(r"^(?P<bld>[A-Z]+)_(?P<corr>C\d+)_(?:test|h[LMH])_(?P<idx>\d+)\.jpe?g$", re.IGNORECASE)


def _safe_float(v: object, default: Optional[float] = None) -> Optional[float]:
    try:
        if v is None:
            return default
        s = str(v).strip()
        if s == "":
            return default
        return float(s)
    except Exception:
        return default


def _safe_int(v: object, default: int = 0) -> int:
    try:
        if v is None:
            return default
        s = str(v).strip()
        if s == "":
            return default
        return int(float(s))
    except Exception:
        return default


def _infer_idx_from_name(name: str, fallback: int = 0) -> int:
    m = re.search(r"_(\d+)(?=\.[^.]+$)", name, re.IGNORECASE)
    if m:
        return _safe_int(m.group(1), fallback)
    return fallback


def _first_nonempty(*vals: object) -> str:
    for v in vals:
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return ""


@dataclass
class RefItem:
    building: str
    corridor: str
    bld_code: str
    corridor_code: str
    ref_filename: str
    ref_path: Path
    rel_path: Path
    idx: int
    dist_m: float


@dataclass
class TestItem:
    building: str
    corridor: str
    bld_code: str
    corridor_code: str
    test_filename: str
    test_path: Path
    rel_path: Path
    idx: int


class IndoorDataset:
    def __init__(self, data_root: Path) -> None:
        self.data_root = Path(data_root)
        if not self.data_root.exists():
            raise FileNotFoundError(f"data_root not found: {self.data_root}")
        self.references: List[RefItem] = []
        self.tests: List[TestItem] = []
        self._ref_seen: set[str] = set()
        self._test_seen: set[str] = set()
        self._scan()

    def _scan(self) -> None:
        loaded = self._scan_from_meta()
        if not loaded:
            logger.warning("No usable metadata loaded. Falling back to tree scan.")
            self._scan_by_tree_fallback()

        self.references.sort(key=lambda x: str(x.ref_path))
        self.tests.sort(key=lambda x: str(x.test_path))

    def _scan_from_meta(self) -> bool:
        loaded_any = False

        global_ref = self.data_root / "global_meta" / "all_reference_index.csv"
        if global_ref.exists():
            self._load_global_reference_index(global_ref)
            loaded_any = loaded_any or bool(self.references)

        for meta_path in sorted(self.data_root.rglob("Meta/reference_meta.csv")):
            self._load_reference_meta(meta_path)
            loaded_any = loaded_any or bool(self.references)

        # Tests are optional for feature building, but still indexed for compatibility.
        for test_name in ("all_test_gt.csv", "all_height_test_gt.csv", "gt.csv"):
            global_test = self.data_root / "global_meta" / test_name
            if global_test.exists():
                self._load_global_test_meta(global_test)
                loaded_any = True

        for meta_path in sorted(self.data_root.rglob("Meta/test_gt.csv")):
            self._load_test_meta(meta_path)
            loaded_any = True
        for meta_path in sorted(self.data_root.rglob("Meta/height_test_gt.csv")):
            self._load_test_meta(meta_path)
            loaded_any = True

        return loaded_any and bool(self.references)

    def _append_ref(self, building: str, corridor: str, ref_path: Path, dist_m: Optional[float], idx: int) -> None:
        key = str(ref_path).replace("\\", "/").lower()
        if key in self._ref_seen:
            return
        if not ref_path.exists():
            logger.warning("Reference file missing: %s", ref_path)
            return
        try:
            rel_path = ref_path.relative_to(self.data_root)
        except ValueError:
            rel_path = Path(building) / corridor / "Reference" / ref_path.name

        m = REF_PATTERN.match(ref_path.name)
        bld_code = m.group("bld").upper() if m else building.upper()
        corr_code = m.group("corr").upper() if m else corridor.upper()
        if dist_m is None:
            dist_m = float(idx)
        self.references.append(
            RefItem(
                building=building,
                corridor=corridor,
                bld_code=bld_code,
                corridor_code=corr_code,
                ref_filename=ref_path.name,
                ref_path=ref_path,
                rel_path=rel_path,
                idx=idx,
                dist_m=float(dist_m),
            )
        )
        self._ref_seen.add(key)

    def _append_test(self, building: str, corridor: str, test_path: Path, idx: int) -> None:
        key = str(test_path).replace("\\", "/").lower()
        if key in self._test_seen:
            return
        if not test_path.exists():
            return
        try:
            rel_path = test_path.relative_to(self.data_root)
        except ValueError:
            rel_path = Path(building) / corridor / "Test" / test_path.name
        m = TEST_PATTERN.match(test_path.name)
        bld_code = m.group("bld").upper() if m else building.upper()
        corr_code = m.group("corr").upper() if m else corridor.upper()
        self.tests.append(
            TestItem(
                building=building,
                corridor=corridor,
                bld_code=bld_code,
                corridor_code=corr_code,
                test_filename=test_path.name,
                test_path=test_path,
                rel_path=rel_path,
                idx=idx,
            )
        )
        self._test_seen.add(key)

    def _load_global_reference_index(self, csv_path: Path) -> None:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                building = _first_nonempty(row.get("building"))
                corridor = _first_nonempty(row.get("corridor"), row.get("corridor_id"))
                rel = _first_nonempty(row.get("ref_path"), row.get("rel_path"))
                filename = _first_nonempty(row.get("ref_filename"), row.get("image_name"), row.get("filename"))
                if rel:
                    ref_path = self.data_root / rel
                elif building and corridor and filename:
                    ref_path = self.data_root / building / corridor / "Reference" / filename
                else:
                    continue
                idx = _safe_int(row.get("idx"), _infer_idx_from_name(ref_path.name, 0))
                dist_m = _safe_float(row.get("dist_m"))
                if dist_m is None:
                    dist_m = _safe_float(row.get("distance_m"))
                self._append_ref(building, corridor, ref_path, dist_m, idx)

    def _load_reference_meta(self, meta_path: Path) -> None:
        if len(meta_path.parents) < 3:
            return
        default_corridor = meta_path.parents[1].name
        default_building = meta_path.parents[2].name
        with meta_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                building = _first_nonempty(row.get("building"), default_building)
                corridor = _first_nonempty(row.get("corridor"), row.get("corridor_id"), default_corridor)
                rel = _first_nonempty(row.get("ref_path"), row.get("rel_path"))
                filename = _first_nonempty(row.get("ref_filename"), row.get("filename"), row.get("image_name"))
                if rel:
                    ref_path = self.data_root / rel
                elif filename:
                    ref_path = self.data_root / building / corridor / "Reference" / filename
                else:
                    continue
                idx = _safe_int(row.get("idx"), _infer_idx_from_name(ref_path.name, 0))
                dist_m = _safe_float(row.get("dist_m"))
                if dist_m is None:
                    dist_m = _safe_float(row.get("distance_m"))
                if dist_m is None:
                    step = _safe_float(row.get("sampling_step_m"), 1.0) or 1.0
                    dist_m = float(idx) * float(step)
                self._append_ref(building, corridor, ref_path, dist_m, idx)

    def _load_global_test_meta(self, csv_path: Path) -> None:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                query_path = _first_nonempty(row.get("query_path"), row.get("test_path"), row.get("rel_path"))
                filename = _first_nonempty(row.get("query_image"), row.get("image_name"), row.get("filename"))
                building = _first_nonempty(row.get("gt_building"), row.get("building"))
                corridor = _first_nonempty(row.get("gt_corridor"), row.get("corridor"), row.get("corridor_id"))
                if query_path:
                    p = self.data_root / query_path
                elif building and corridor and filename:
                    p = self.data_root / building / corridor / "Test" / filename
                else:
                    continue
                idx = _safe_int(row.get("idx"), _infer_idx_from_name(p.name, 0))
                self._append_test(building, corridor, p, idx)

    def _load_test_meta(self, meta_path: Path) -> None:
        if len(meta_path.parents) < 3:
            return
        default_corridor = meta_path.parents[1].name
        default_building = meta_path.parents[2].name
        with meta_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                query_path = _first_nonempty(row.get("query_path"), row.get("test_path"), row.get("rel_path"))
                filename = _first_nonempty(row.get("query_image"), row.get("image_name"), row.get("filename"))
                building = _first_nonempty(row.get("gt_building"), row.get("building"), default_building)
                corridor = _first_nonempty(
                    row.get("gt_corridor"),
                    row.get("corridor"),
                    row.get("corridor_id"),
                    default_corridor,
                )
                if query_path:
                    p = self.data_root / query_path
                elif filename:
                    p = self.data_root / building / corridor / "Test" / filename
                else:
                    continue
                idx = _safe_int(row.get("idx"), _infer_idx_from_name(p.name, 0))
                self._append_test(building, corridor, p, idx)

    def _scan_by_tree_fallback(self) -> None:
        for path in self.data_root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            rel = path.relative_to(self.data_root)
            parts = rel.parts
            if "Reference" in parts:
                idx_ref = parts.index("Reference")
                if idx_ref < 2:
                    continue
                building = parts[idx_ref - 2]
                corridor = parts[idx_ref - 1]
                idx = _infer_idx_from_name(path.name, 0)
                self._append_ref(building, corridor, path, float(idx), idx)
            elif "Test" in parts:
                idx_test = parts.index("Test")
                if idx_test < 2:
                    continue
                building = parts[idx_test - 2]
                corridor = parts[idx_test - 1]
                idx = _infer_idx_from_name(path.name, 0)
                self._append_test(building, corridor, path, idx)


def write_ref_meta_csv(ref_items: List[RefItem], data_root: Path, csv_path: Path) -> None:
    fields = ["building", "corridor", "ref_filename", "ref_path", "idx", "dist_m", "feature_path"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in ref_items:
            try:
                ref_rel = item.ref_path.relative_to(data_root)
            except ValueError:
                ref_rel = item.rel_path
            feature_rel = ref_rel.with_suffix(".npz")
            writer.writerow(
                {
                    "building": item.building,
                    "corridor": item.corridor,
                    "ref_filename": item.ref_filename,
                    "ref_path": str(ref_rel),
                    "idx": item.idx,
                    "dist_m": f"{item.dist_m:.3f}",
                    "feature_path": str(feature_rel),
                }
            )
