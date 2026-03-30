import argparse
import csv
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import random

from PIL import Image


VALID_LABELS = ("HP", "SSA")
IMAGE_COL_CANDIDATES = ("Image Name", "image_name", "File Name", "filename")
LABEL_COL_CANDIDATES = ("Majority Vote Label", "Label", "Class")
SPLITS = ("train", "val", "test")
SPLIT_RATIOS = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1,
}
SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare MHIST as an ImageFolder-compatible binary dataset."
    )
    parser.add_argument("--images_dir", required=True, help="Path to the flat image folder.")
    parser.add_argument("--annotations", required=True, help="Path to annotations.csv.")
    parser.add_argument("--out_dir", default="mhist_binary", help="Output dataset directory.")
    parser.add_argument("--seed", type=int, default=SEED, help="Seed for stratified split.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory first if it already exists.",
    )
    return parser.parse_args()


def _pick_column(fieldnames, candidates, kind: str):
    if not fieldnames:
        raise ValueError("Annotation file is missing a header row.")
    for candidate in candidates:
        if candidate in fieldnames:
            return candidate
    raise ValueError(
        f"Could not find a {kind} column. Tried: {list(candidates)}. Found: {list(fieldnames)}"
    )


def read_annotations(path: Path):
    rows = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        image_col = _pick_column(reader.fieldnames, IMAGE_COL_CANDIDATES, "filename")
        label_col = _pick_column(reader.fieldnames, LABEL_COL_CANDIDATES, "label")
        seen_labels = set()

        for row in reader:
            image_name = str(row[image_col]).strip()
            label = str(row[label_col]).strip().upper()
            if not image_name:
                continue
            seen_labels.add(label)
            if label not in VALID_LABELS:
                sorted_labels = sorted(seen_labels)
                raise ValueError(
                    f"Unexpected label '{label}' for image '{image_name}'. "
                    f"Expected MHIST labels {VALID_LABELS}, but saw labels like {sorted_labels}. "
                    f"This may be the wrong dataset or metadata file."
                )
            rows.append((image_name, label))

    if not rows:
        raise ValueError("No valid annotation rows were found.")
    return rows


def stratified_split(rows, seed=SEED):
    grouped = defaultdict(list)
    for image_name, label in rows:
        grouped[label].append(image_name)

    rng = random.Random(seed)
    assignments = {}
    for label, image_names in grouped.items():
        image_names = sorted(image_names)
        rng.shuffle(image_names)

        n_total = len(image_names)
        n_train = int(n_total * SPLIT_RATIOS["train"])
        n_val = int(n_total * SPLIT_RATIOS["val"])
        n_test = n_total - n_train - n_val

        if n_total >= 3:
            if n_val == 0:
                n_val = 1
                n_train = max(n_train - 1, 1)
            if n_test == 0:
                n_test = 1
                n_train = max(n_train - 1, 1)
            n_train = n_total - n_val - n_test

        split_bounds = {
            "train": image_names[:n_train],
            "val": image_names[n_train:n_train + n_val],
            "test": image_names[n_train + n_val:n_train + n_val + n_test],
        }

        for split_name, split_images in split_bounds.items():
            for image_name in split_images:
                assignments[image_name] = (split_name, label)

    return assignments


def prepare_output_dirs(out_dir: Path, overwrite: bool = False):
    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
    for split_name in SPLITS:
        for label in VALID_LABELS:
            (out_dir / split_name / label).mkdir(parents=True, exist_ok=True)


def copy_or_convert_image(src: Path, dst_dir: Path):
    dst_path = dst_dir / src.name
    if src.suffix.lower() in {".tif", ".tiff"}:
        try:
            shutil.copy2(src, dst_path)
            return dst_path
        except Exception:
            with Image.open(src) as image:
                png_path = dst_path.with_suffix(".png")
                image.convert("RGB").save(png_path)
                return png_path

    shutil.copy2(src, dst_path)
    return dst_path


def build_image_index(images_dir: Path):
    index = {}
    for path in images_dir.rglob("*"):
        if not path.is_file():
            continue
        index.setdefault(path.name, path)
    return index


def print_split_counts(split_counts):
    print("Done. Class counts by split:")
    for split_name in SPLITS:
        counts = split_counts[split_name]
        total = sum(counts.values())
        print(
            f"  {split_name}: total={total} "
            + " ".join(f"{label}={counts.get(label, 0)}" for label in VALID_LABELS)
        )


def main():
    args = parse_args()
    images_dir = Path(args.images_dir)
    annotations_path = Path(args.annotations)
    out_dir = Path(args.out_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

    rows = read_annotations(annotations_path)
    assignments = stratified_split(rows, seed=args.seed)
    prepare_output_dirs(out_dir, overwrite=args.overwrite)
    image_index = build_image_index(images_dir)

    split_counts = {split_name: Counter() for split_name in SPLITS}
    copied = 0

    for image_name, (split_name, label) in assignments.items():
        src_path = image_index.get(image_name)
        if src_path is None or not src_path.exists():
            raise FileNotFoundError(
                f"Missing source image referenced in annotations: {image_name}. "
                f"Searched recursively under {images_dir}."
            )

        dst_dir = out_dir / split_name / label
        copy_or_convert_image(src_path, dst_dir)
        split_counts[split_name][label] += 1
        copied += 1

    print(f"Prepared {copied} MHIST images in {out_dir}")
    print(f"Source root: {images_dir}")
    print(f"Annotations: {annotations_path}")
    print(f"Seed: {args.seed}")
    print_split_counts(split_counts)


if __name__ == "__main__":
    main()
