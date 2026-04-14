from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from evaluation_utils import (
    group_sequence_rows,
    read_csv_rows,
    resolve_sequence_frames,
    write_csv,
)
from sequence_metadata_tools import reconcile_sequence_meta


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _safe_imread(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        return img
    except Exception:
        return None


def _safe_imwrite(path: Path, image: np.ndarray, jpeg_quality: int = 95) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() if path.suffix else ".jpg"
    ext = ext if ext in IMAGE_EXTS else ".jpg"
    params: List[int] = []
    if ext in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    ok, enc = cv2.imencode(ext, image, params)
    if not ok:
        return False
    enc.tofile(str(path))
    return True


def preprocess_image(gray: np.ndarray, max_long_edge: int, normalize: bool) -> np.ndarray:
    out = gray
    if normalize:
        out = cv2.normalize(out, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        out = out.astype(np.uint8)
    if max_long_edge > 0:
        h, w = out.shape[:2]
        long_edge = max(h, w)
        if long_edge > max_long_edge:
            scale = max_long_edge / float(long_edge)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            out = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def collect_image_paths(data_root: Path, exclude_root: Path | None = None) -> List[Path]:
    out: List[Path] = []
    for p in data_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        if exclude_root is not None:
            try:
                _ = p.relative_to(exclude_root)
                continue
            except ValueError:
                pass
        parts = set(p.parts)
        if "Reference" in parts or "Test" in parts or "SequenceFrames" in parts:
            out.append(p)
    out.sort(key=lambda x: str(x))
    return out


def copy_metadata_tree(data_root: Path, out_root: Path) -> None:
    for p in data_root.rglob("*"):
        if not p.is_file():
            continue
        rel = None
        try:
            rel = p.relative_to(data_root)
        except ValueError:
            continue
        if p.suffix.lower() not in {".csv", ".yaml", ".yml"}:
            continue
        parts = rel.parts
        if "Meta" in parts or (len(parts) >= 1 and parts[0] == "global_meta"):
            dst = out_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(p), str(dst))


def rebuild_global_gt(out_root: Path) -> Tuple[Path, Path]:
    global_meta = out_root / "global_meta"
    all_ref = global_meta / "all_reference_index.csv"
    all_test = global_meta / "all_test_gt.csv"
    all_height = global_meta / "all_height_test_gt.csv"
    all_seq = global_meta / "all_sequence_meta.csv"

    if not all_test.exists() or not all_height.exists():
        raise FileNotFoundError(
            "Missing all_test_gt.csv or all_height_test_gt.csv under output/global_meta after preprocess copy."
        )

    rows_ref = read_csv_rows(all_ref) if all_ref.exists() else []
    rows_test = read_csv_rows(all_test)
    rows_height = read_csv_rows(all_height)

    resolved_ref_rows: List[Dict] = []
    for row in rows_ref:
        b = str(row.get("building") or "").strip()
        c = str(row.get("corridor_id") or row.get("corridor") or "").strip()
        img = str(row.get("image_name") or row.get("ref_filename") or "").strip()
        resolved_ref_rows.append(
            {
                **row,
                "corridor": c,
                "ref_filename": img,
                "ref_path": f"{b}/{c}/Reference/{img}" if b and c and img else "",
                "dist_m": row.get("distance_m", row.get("dist_m", "")),
            }
        )
    if resolved_ref_rows:
        write_csv(global_meta / "all_reference_index_resolved.csv", resolved_ref_rows)

    gt_rows: List[Dict] = []
    resolved_test_rows: List[Dict] = []
    resolved_height_rows: List[Dict] = []

    for row in rows_test:
        b = str(row.get("building") or "").strip()
        c = str(row.get("corridor_id") or row.get("corridor") or "").strip()
        img = str(row.get("image_name") or "").strip()
        query_path = f"{b}/{c}/Test/{img}" if b and c and img else ""
        resolved_test_rows.append(
            {
                **row,
                "corridor": c,
                "query_path": query_path,
                "gt_dist_m": row.get("gt_distance_m", ""),
            }
        )
        gt_rows.append(
            {
                "query_path": query_path,
                "query_image": img,
                "gt_building": b,
                "gt_corridor": c,
                "gt_dist_m": row.get("gt_distance_m", ""),
                "query_type": "single_test",
                "capture_device": str(row.get("capture_device") or ""),
                "height_level": "",
                "notes": str(row.get("notes") or ""),
            }
        )

    for row in rows_height:
        b = str(row.get("building") or "").strip()
        c = str(row.get("corridor_id") or row.get("corridor") or "").strip()
        img = str(row.get("image_name") or "").strip()
        h = str(row.get("height_level") or "").strip()
        query_path = f"{b}/{c}/Test/{img}" if b and c and img else ""
        resolved_height_rows.append(
            {
                **row,
                "corridor": c,
                "query_path": query_path,
                "gt_dist_m": row.get("gt_distance_m", ""),
            }
        )
        gt_rows.append(
            {
                "query_path": query_path,
                "query_image": img,
                "gt_building": b,
                "gt_corridor": c,
                "gt_dist_m": row.get("gt_distance_m", ""),
                "query_type": f"height_{h}" if h else "height_test",
                "capture_device": str(row.get("capture_device") or ""),
                "height_level": h,
                "notes": str(row.get("notes") or ""),
            }
        )

    gt_csv = global_meta / "gt.csv"
    write_csv(gt_csv, gt_rows)
    write_csv(global_meta / "all_test_gt_resolved.csv", resolved_test_rows)
    write_csv(global_meta / "all_height_test_gt_resolved.csv", resolved_height_rows)

    # Expanded sequence manifest from existing SequenceFrames (no mp4 extraction).
    seq_rows = read_csv_rows(all_seq) if all_seq.exists() else []
    grouped = group_sequence_rows(seq_rows)
    expanded_rows: List[Dict] = []
    for (b, c, sid, stype), rows in sorted(grouped.items()):
        frames = resolve_sequence_frames(out_root, b, c, sid, rows)
        for i, fr in enumerate(frames, start=1):
            frame_path = Path(fr["frame_path"])
            try:
                frame_rel = frame_path.relative_to(out_root)
            except ValueError:
                frame_rel = frame_path
            expanded_rows.append(
                {
                    "building": b,
                    "corridor": c,
                    "sequence_id": sid,
                    "sequence_type": stype,
                    "frame_index": fr.get("frame_index", i),
                    "frame_name": fr.get("frame_name", frame_path.name),
                    "frame_path": str(frame_rel),
                    "start_m": fr.get("start_m", ""),
                    "end_m": fr.get("end_m", ""),
                    "capture_device": fr.get("capture_device", ""),
                }
            )
    seq_expanded = global_meta / "all_sequence_meta_expanded.csv"
    write_csv(seq_expanded, expanded_rows)
    return gt_csv, seq_expanded


def run_preprocess(
    data_root: Path,
    output_root: Path,
    max_long_edge: int,
    normalize: bool,
    jpeg_quality: int,
    overwrite: bool,
    reconcile_meta: bool,
) -> None:
    if not data_root.exists():
        raise FileNotFoundError(f"data_root not found: {data_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    copy_metadata_tree(data_root, output_root)

    exclude = None
    try:
        _ = output_root.relative_to(data_root)
        exclude = output_root
    except ValueError:
        exclude = None
    images = collect_image_paths(data_root, exclude_root=exclude)
    if not images:
        raise RuntimeError(
            f"No images found under {data_root} for Reference/Test/SequenceFrames."
        )

    log_rows: List[Dict] = []
    ok_count = 0
    for src in images:
        rel = src.relative_to(data_root)
        dst = output_root / rel
        if dst.exists() and not overwrite:
            log_rows.append(
                {
                    "src_path": str(rel),
                    "dst_path": str(rel),
                    "status": "skip_exists",
                    "src_shape": "",
                    "dst_shape": "",
                }
            )
            continue

        gray = _safe_imread(src)
        if gray is None:
            log_rows.append(
                {
                    "src_path": str(rel),
                    "dst_path": str(rel),
                    "status": "read_fail",
                    "src_shape": "",
                    "dst_shape": "",
                }
            )
            continue

        src_shape = f"{gray.shape[1]}x{gray.shape[0]}"
        proc = preprocess_image(gray, max_long_edge=max_long_edge, normalize=normalize)
        dst_shape = f"{proc.shape[1]}x{proc.shape[0]}"
        ok = _safe_imwrite(dst, proc, jpeg_quality=jpeg_quality)
        status = "ok" if ok else "write_fail"
        if ok:
            ok_count += 1
        log_rows.append(
            {
                "src_path": str(rel),
                "dst_path": str(rel),
                "status": status,
                "src_shape": src_shape,
                "dst_shape": dst_shape,
            }
        )

    log_csv = output_root / "global_meta" / "preprocess_log.csv"
    write_csv(log_csv, log_rows)

    if reconcile_meta:
        seq_rows, seq_report = reconcile_sequence_meta(output_root)
        print(f"[INFO] reconciled sequence rows: {len(seq_rows)}")
        print(f"[INFO] reconcile report rows: {len(seq_report)}")

    gt_csv, seq_expanded = rebuild_global_gt(output_root)
    print(f"[INFO] preprocessed images: {ok_count}/{len(images)}")
    print(f"[INFO] preprocess log: {log_csv}")
    print(f"[INFO] normalized gt: {gt_csv}")
    print(f"[INFO] sequence expanded meta: {seq_expanded}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Database4.0 preprocessing entry.")
    parser.add_argument("--data_root", required=True, help="Raw Database4.0 root")
    parser.add_argument("--output_root", required=True, help="Preprocessed output root")
    parser.add_argument("--max_long_edge", type=int, default=960)
    parser.add_argument("--normalize", action="store_true", help="Apply min-max intensity normalization")
    parser.add_argument("--jpeg_quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_reconcile_sequence_meta", action="store_true")
    args = parser.parse_args()

    run_preprocess(
        data_root=Path(args.data_root),
        output_root=Path(args.output_root),
        max_long_edge=args.max_long_edge,
        normalize=bool(args.normalize),
        jpeg_quality=args.jpeg_quality,
        overwrite=bool(args.overwrite),
        reconcile_meta=not bool(args.skip_reconcile_sequence_meta),
    )


if __name__ == "__main__":
    main()
