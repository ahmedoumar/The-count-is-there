#!/usr/bin/env python3
"""Download and prepare the CountBenchQA dataset for probe transfer evaluation.

Downloads ``vikhyatk/CountBenchQA`` from HuggingFace, filters to counts 2-9
(matching the probe training range), and saves in the project's standard format:

    data/countbench/metadata.jsonl   — one JSON per line
    data/countbench/images/          — saved PNG files

Usage:
    python prepare_countbench.py [--output_dir data/countbench] [--dry_run]
"""

import argparse
import io
import json
import math
import os
import random
import sys
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print(
        "ERROR: The 'datasets' library is required.  Install with:\n"
        "  pip install datasets"
    )
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print(
        "ERROR: Pillow is required.  Install with:\n"
        "  pip install Pillow"
    )
    sys.exit(1)


MIN_COUNT = 2
MAX_COUNT = 9


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare CountBenchQA for probe transfer evaluation."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/countbench",
        help="Directory to save formatted data (default: data/countbench)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print statistics without saving anything",
    )
    parser.add_argument(
        "--percentage",
        type=float,
        default=1.0,
        help=(
            "Fraction of data to keep (0.0-1.0), sampled in a stratified "
            "manner by count class. E.g. --percentage 0.25 keeps ~25%% of "
            "each count bucket. Default: 1.0 (keep all)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified subsampling (default: 42)",
    )
    args = parser.parse_args()

    print("Loading vikhyatk/CountBenchQA from HuggingFace...")
    ds = load_dataset("vikhyatk/CountBenchQA", split="test")

    print(f"Loaded {len(ds)} samples.")

    # Inspect column names
    print(f"Columns: {ds.column_names}")

    # Determine the count, question, and image column names
    # CountBenchQA has: image, question, number
    count_col = "number"
    question_col = "question"
    image_col = "image"

    # Filter to counts within [MIN_COUNT, MAX_COUNT]
    filtered = []
    count_distribution = {}
    skipped_count = 0

    for idx, sample in enumerate(ds):
        count = sample[count_col]
        if not isinstance(count, int):
            try:
                count = int(count)
            except (ValueError, TypeError):
                skipped_count += 1
                continue

        if count < MIN_COUNT or count > MAX_COUNT:
            skipped_count += 1
            continue

        filtered.append({
            "index": idx,
            "count": count,
            "question": sample[question_col],
            "image": sample[image_col],
        })
        count_distribution[count] = count_distribution.get(count, 0) + 1

    print(f"\nFiltered to counts [{MIN_COUNT}, {MAX_COUNT}]: {len(filtered)} samples")
    print(f"Skipped: {skipped_count} samples (outside range or invalid)")
    print("\nCount distribution (before subsampling):")
    for c in sorted(count_distribution.keys()):
        print(f"  count={c}: {count_distribution[c]} images")

    # ── Stratified subsampling ────────────────────────────────────────────
    if 0.0 < args.percentage < 1.0:
        rng = random.Random(args.seed)
        by_count = {}
        for item in filtered:
            by_count.setdefault(item["count"], []).append(item)

        subsampled = []
        for c in sorted(by_count.keys()):
            bucket = by_count[c]
            k = max(1, math.ceil(len(bucket) * args.percentage))
            rng.shuffle(bucket)
            subsampled.extend(bucket[:k])

        filtered = subsampled
        # Recompute distribution
        count_distribution = {}
        for item in filtered:
            count_distribution[item["count"]] = count_distribution.get(item["count"], 0) + 1

        print(f"\nStratified subsampling at {args.percentage:.0%} (seed={args.seed}):")
        print(f"  Kept {len(filtered)} samples")
        print("  Count distribution (after subsampling):")
        for c in sorted(count_distribution.keys()):
            print(f"    count={c}: {count_distribution[c]} images")

    if args.dry_run:
        print("\n[DRY RUN] No files saved.")
        return

    # Create output directories
    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "metadata.jsonl"
    metadata_entries = []

    print(f"\nSaving {len(filtered)} images to {images_dir}...")
    for i, sample in enumerate(filtered):
        image_id = f"countbench_{i:04d}.png"
        image_path = images_dir / image_id

        # Save the image as PNG
        img = sample["image"]
        if isinstance(img, Image.Image):
            img.save(str(image_path), format="PNG")
        elif isinstance(img, bytes):
            Image.open(io.BytesIO(img)).save(str(image_path), format="PNG")
        elif isinstance(img, dict) and "bytes" in img:
            Image.open(io.BytesIO(img["bytes"])).save(str(image_path), format="PNG")
        else:
            print(f"  [WARN] Unexpected image type for sample {i}: {type(img)}. Skipping.")
            continue

        entry = {
            "id": image_id,
            "count": sample["count"],
            "question": sample["question"],
            "image_path": str(output_dir / "images" / image_id),
        }
        metadata_entries.append(entry)

        if (i + 1) % 100 == 0:
            print(f"  Saved {i + 1}/{len(filtered)} images...")

    # Write metadata.jsonl
    with open(metadata_path, "w") as f:
        for entry in metadata_entries:
            f.write(json.dumps(entry) + "\n")

    print(f"\nDone! Saved {len(metadata_entries)} samples.")
    print(f"  Images:   {images_dir}")
    print(f"  Metadata: {metadata_path}")

    # Quick verification
    print("\nSample metadata entries:")
    for entry in metadata_entries[:3]:
        print(f"  {json.dumps(entry)}")


if __name__ == "__main__":
    main()
