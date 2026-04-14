from __future__ import annotations

import argparse
from pathlib import Path

from sequence_metadata_tools import reconcile_sequence_meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconcile SequenceFrames directory names, sequence_id and frame_name consistency. "
        "Optional manual entry point; preprocess_dataset can run the same reconcile step."
    )
    parser.add_argument("--data_root", required=True, help="Database4.0 root (or preprocessed root)")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"data_root not found: {data_root}")

    all_rows, reports = reconcile_sequence_meta(data_root)
    print(f"[INFO] reconciled rows: {len(all_rows)}")
    print(f"[INFO] reconcile report rows: {len(reports)}")
    print(f"[INFO] global meta: {data_root / 'global_meta' / 'all_sequence_meta.csv'}")
    print(f"[INFO] report: {data_root / 'global_meta' / 'sequence_meta_reconcile_report.csv'}")


if __name__ == "__main__":
    main()
