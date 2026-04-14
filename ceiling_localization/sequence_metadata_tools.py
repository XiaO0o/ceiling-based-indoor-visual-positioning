from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple

from evaluation_utils import list_image_files, parse_frame_index, read_csv_rows, write_csv


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def _discover_seq_dirs(seq_root: Path) -> List[Path]:
    if not seq_root.exists():
        return []
    out: List[Path] = []
    for p in seq_root.iterdir():
        if p.is_dir():
            out.append(p)
    out.sort(key=lambda x: str(x))
    return out


def _files_for_sequence(seq_root: Path, sequence_id: str) -> List[Path]:
    sid = _norm(sequence_id)
    # 1) strict dir match
    strict_dir = seq_root / sequence_id
    if strict_dir.exists() and strict_dir.is_dir():
        files = list_image_files(strict_dir)
        if files:
            return files

    # 2) case-insensitive dir match
    for d in _discover_seq_dirs(seq_root):
        if _norm(d.name) == sid:
            files = list_image_files(d)
            if files:
                return files

    # 3) fallback: filename contains sequence_id token
    files = [p for p in list_image_files(seq_root) if sid in _norm(p.name) or sid in _norm(str(p.parent))]
    files.sort(key=lambda p: (parse_frame_index(p.name, 0), str(p)))
    return files


def _files_from_explicit_frame_names(seq_root: Path, rows: List[Dict[str, str]]) -> List[Path]:
    name_rows = [r for r in rows if str(r.get("frame_name") or "").strip()]
    if not name_rows:
        return []
    by_name: Dict[str, Path] = {}
    for p in list_image_files(seq_root):
        by_name[p.name] = p
    out: List[Path] = []
    for r in sorted(name_rows, key=lambda x: int(float(x.get("frame_index") or 0))):
        fname = str(r.get("frame_name") or "").strip()
        if fname in by_name:
            out.append(by_name[fname])
    return out


def _group_rows_by_sequence(rows: List[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    out: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        sid = (r.get("sequence_id") or r.get("seq_id") or "").strip()
        if not sid:
            continue
        out.setdefault(sid, []).append(r)
    return out


def _row_template(rows: List[Dict[str, str]], building: str, corridor: str, sid: str) -> Dict[str, str]:
    src = rows[0] if rows else {}
    return {
        "sequence_id": sid,
        "sequence_type": (src.get("sequence_type") or "").strip(),
        "frame_name": "",
        "frame_index": "",
        "building": building,
        "corridor_id": corridor,
        "start_m": str(src.get("start_m") or ""),
        "end_m": str(src.get("end_m") or ""),
        "capture_mode": str(src.get("capture_mode") or ""),
        "capture_height_level": str(src.get("capture_height_level") or ""),
        "capture_device": str(src.get("capture_device") or ""),
        "nominal_frame_count": str(src.get("nominal_frame_count") or ""),
        "notes": str(src.get("notes") or ""),
    }


def _build_rows_for_sequence(
    rows: List[Dict[str, str]],
    building: str,
    corridor: str,
    sid: str,
    frame_files: List[Path],
) -> Tuple[List[Dict[str, str]], Dict]:
    tmpl = _row_template(rows, building, corridor, sid)
    out_rows: List[Dict[str, str]] = []

    # If we have explicit frame rows and all files exist, keep but normalize ordering.
    explicit = [r for r in rows if str(r.get("frame_name") or "").strip()]
    explicit_ok = False
    if explicit:
        names = [str(r.get("frame_name") or "").strip() for r in explicit]
        name_set = set(names)
        file_name_set = {p.name for p in frame_files}
        explicit_ok = name_set.issubset(file_name_set) and len(name_set) == len(names)

    if explicit_ok:
        explicit_sorted = sorted(explicit, key=lambda r: int(float(r.get("frame_index") or 0)))
        for i, r in enumerate(explicit_sorted, start=1):
            rr = dict(tmpl)
            rr["frame_name"] = str(r.get("frame_name") or "").strip()
            rr["frame_index"] = str(int(float(r.get("frame_index") or i)))
            # keep sequence-level fields if explicitly set
            for k in ("sequence_type", "start_m", "end_m", "capture_mode", "capture_height_level", "capture_device", "nominal_frame_count", "notes"):
                v = str(r.get(k) or "").strip()
                if v:
                    rr[k] = v
            out_rows.append(rr)
    else:
        # Rebuild from actual files.
        sorted_files = sorted(frame_files, key=lambda p: (parse_frame_index(p.name, 0), str(p)))
        for i, p in enumerate(sorted_files, start=1):
            rr = dict(tmpl)
            rr["frame_name"] = p.name
            rr["frame_index"] = str(i)
            out_rows.append(rr)
        if out_rows and not out_rows[0].get("nominal_frame_count"):
            out_rows[0]["nominal_frame_count"] = str(len(out_rows))

    report = {
        "sequence_id": sid,
        "building": building,
        "corridor": corridor,
        "rows_before": len(rows),
        "rows_after": len(out_rows),
        "files_found": len(frame_files),
        "explicit_ok": int(explicit_ok),
        "corrected": int(
            (len(rows) != len(out_rows))
            or (not explicit_ok)
            or any((rows[i].get("frame_name", "") if i < len(rows) else "") != out_rows[i]["frame_name"] for i in range(min(len(rows), len(out_rows))))
        ),
    }
    return out_rows, report


def reconcile_sequence_meta(data_root: Path) -> Tuple[List[Dict], List[Dict]]:
    """
    Reconcile sequence metadata so that:
    1) sequence_id matches actual SequenceFrames grouping
    2) frame_name entries refer to existing files
    3) global_meta/all_sequence_meta.csv is consistent with local Meta/sequence_meta.csv files
    """
    meta_files = sorted(data_root.rglob("Meta/sequence_meta.csv"))
    all_rows: List[Dict] = []
    reports: List[Dict] = []

    for meta in meta_files:
        # .../<Building>/<Corridor>/Meta/sequence_meta.csv
        if len(meta.parents) < 3:
            continue
        corridor = meta.parents[1].name
        building = meta.parents[2].name
        seq_root = data_root / building / corridor / "SequenceFrames"

        local_rows = read_csv_rows(meta)
        grouped = _group_rows_by_sequence(local_rows)
        reconciled_local_rows: List[Dict] = []

        # Process sequence ids declared in meta
        for sid, rows in sorted(grouped.items(), key=lambda kv: kv[0]):
            files = _files_for_sequence(seq_root, sid)
            if not files:
                files = _files_from_explicit_frame_names(seq_root, rows)
            new_rows, rpt = _build_rows_for_sequence(rows, building, corridor, sid, files)
            reconciled_local_rows.extend(new_rows)
            reports.append(rpt)

        # Also detect undeclared sequence directories/files and add them.
        declared = {sid for sid in grouped.keys()}
        for seq_dir in _discover_seq_dirs(seq_root):
            sid = seq_dir.name
            if sid in declared:
                continue
            files = list_image_files(seq_dir)
            if not files:
                continue
            new_rows, rpt = _build_rows_for_sequence([], building, corridor, sid, files)
            if not new_rows:
                continue
            # infer sequence_type
            sid_low = sid.lower()
            if sid_low.startswith("pf"):
                for r in new_rows:
                    r["sequence_type"] = "particle_filter"
            elif sid_low.startswith("seq5"):
                for r in new_rows:
                    r["sequence_type"] = "seq5"
            reconciled_local_rows.extend(new_rows)
            rpt["corrected"] = 1
            reports.append(rpt)

        # Deduplicate by (sequence_id, frame_name)
        dedup: Dict[Tuple[str, str], Dict] = {}
        for r in reconciled_local_rows:
            k = (str(r.get("sequence_id") or "").strip(), str(r.get("frame_name") or "").strip())
            if not k[0]:
                continue
            if not k[1]:
                # keep sequence-level rows without explicit frame only if we don't have framed rows
                continue
            dedup[k] = r
        final_rows = list(dedup.values())
        final_rows.sort(
            key=lambda r: (
                str(r.get("sequence_id") or ""),
                int(float(r.get("frame_index") or 0)),
                str(r.get("frame_name") or ""),
            )
        )

        fields = [
            "sequence_id",
            "sequence_type",
            "frame_name",
            "frame_index",
            "building",
            "corridor_id",
            "start_m",
            "end_m",
            "capture_mode",
            "capture_height_level",
            "capture_device",
            "nominal_frame_count",
            "notes",
        ]
        write_csv(meta, final_rows, fieldnames=fields)
        all_rows.extend(final_rows)

    # rebuild global all_sequence_meta.csv
    global_meta = data_root / "global_meta"
    global_meta.mkdir(parents=True, exist_ok=True)
    all_rows_sorted = sorted(
        all_rows,
        key=lambda r: (
            str(r.get("building") or ""),
            str(r.get("corridor_id") or ""),
            str(r.get("sequence_id") or ""),
            int(float(r.get("frame_index") or 0)),
            str(r.get("frame_name") or ""),
        ),
    )
    write_csv(
        global_meta / "all_sequence_meta.csv",
        all_rows_sorted,
        fieldnames=[
            "sequence_id",
            "sequence_type",
            "frame_name",
            "frame_index",
            "building",
            "corridor_id",
            "start_m",
            "end_m",
            "capture_mode",
            "capture_height_level",
            "capture_device",
            "nominal_frame_count",
            "notes",
        ],
    )

    # detailed report
    report_fields = [
        "sequence_id",
        "building",
        "corridor",
        "rows_before",
        "rows_after",
        "files_found",
        "explicit_ok",
        "corrected",
    ]
    write_csv(global_meta / "sequence_meta_reconcile_report.csv", reports, fieldnames=report_fields)
    return all_rows_sorted, reports
