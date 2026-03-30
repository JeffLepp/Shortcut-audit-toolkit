import os
import shutil
import random
from pathlib import Path

random.seed(42)

# CHANGE THIS (BOTH) POINT TO DIR CONTAINING EXTRACT FOLDER
base_dir_download = Path('C:\\Users\\jeffe\\Downloads')
base_dir = Path(r"C:\Users\jeffe\Desktop\Spr2026\SURCA")

# === EDIT THESE PATHS ===
train_src = base_dir_download / "NCT-CRC-HE-100K" / "NCT-CRC-HE-100K"
test_src  = base_dir_download / "CRC-VAL-HE-7K" / "CRC-VAL-HE-7K"
output_root = base_dir / "crc_binary"

val_split = 0.1  # 10% for validation

def copy_images(src_folder, dest_folder):
    dest_folder.mkdir(parents=True, exist_ok=True)
    for img in src_folder.glob("*"):
        shutil.copy(img, dest_folder / img.name)

def process_training():
    for class_dir in train_src.iterdir():
        if not class_dir.is_dir():
            continue

        label = "TUM" if class_dir.name == "TUM" else "NON"

        images = list(class_dir.glob("*"))
        random.shuffle(images)

        split_idx = int(len(images) * (1 - val_split))
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        for img in train_imgs:
            dest = output_root / "train" / label
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(img, dest / img.name)

        for img in val_imgs:
            dest = output_root / "val" / label
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(img, dest / img.name)

def process_test():
    for class_dir in test_src.iterdir():
        if not class_dir.is_dir():
            continue

        label = "TUM" if class_dir.name == "TUM" else "NON"

        for img in class_dir.glob("*"):
            dest = output_root / "test" / label
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(img, dest / img.name)

print("Processing training set...")
process_training()

print("Processing test set...")
process_test()

print("Done.")
