"""Organize flat ASL image files into class subfolders by filename prefix."""

import argparse
import os
import shutil
from collections import Counter

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def extract_label(filename: str) -> str:
    """Extract class label from filename prefix (e.g., 'A_test.jpg' -> 'A')."""
    stem = os.path.splitext(filename)[0]
    return stem.split("_", 1)[0].strip()


def organize_dataset(
    source_dir: str,
    dest_dir: str,
    copy_files: bool = False,
    dry_run: bool = False,
) -> None:
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    counts: Counter[str] = Counter()
    skipped = 0

    for entry in sorted(os.scandir(source_dir), key=lambda e: e.name):
        if not entry.is_file():
            continue
        if not entry.name.lower().endswith(IMAGE_EXTENSIONS):
            skipped += 1
            continue

        label = extract_label(entry.name)
        if not label:
            skipped += 1
            print(f"[skip] Could not derive label from: {entry.name}")
            continue

        label_folder = os.path.join(dest_dir, label)
        dst_path = os.path.join(label_folder, entry.name)
        counts[label] += 1

        if dry_run:
            action = "COPY" if copy_files else "MOVE"
            print(f"[dry-run] {action}: {entry.path} -> {dst_path}")
            continue

        os.makedirs(label_folder, exist_ok=True)
        if os.path.abspath(entry.path) == os.path.abspath(dst_path):
            continue

        if copy_files:
            shutil.copy2(entry.path, dst_path)
        else:
            shutil.move(entry.path, dst_path)

    total = sum(counts.values())
    print(f"Processed {total} image(s) across {len(counts)} class(es) (skipped {skipped}).")
    if counts:
        for label in sorted(counts):
            print(f"  {label}: {counts[label]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Organize flat image files into label subfolders.")
    parser.add_argument("--source", default="dataset", help="Directory containing flat image files.")
    parser.add_argument(
        "--dest",
        default=None,
        help="Destination directory for class subfolders (defaults to --source).",
    )
    parser.add_argument("--copy", action="store_true", help="Copy files instead of moving them.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned file operations without modifying disk.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dest = args.dest if args.dest is not None else args.source
    organize_dataset(args.source, dest, copy_files=args.copy, dry_run=args.dry_run)
