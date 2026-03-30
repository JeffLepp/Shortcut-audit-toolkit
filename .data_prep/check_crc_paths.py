from pathlib import Path

base_dir = Path(r"C:\Users\jeffe\Downloads")

train_src = base_dir / "NCT-CRC-HE-100K" / "NCT-CRC-HE-100K"
test_src  = base_dir / "CRC-VAL-HE-7K" / "CRC-VAL-HE-7K"

print("train_src exists:", train_src.exists(), train_src)
print("test_src  exists:", test_src.exists(), test_src)

def inspect(root: Path, name: str):
    print(f"\n--- Inspect {name} ---")
    if not root.exists():
        print("MISSING")
        return
    kids = list(root.iterdir())
    print("Entries at root:", len(kids))
    print("First 10 entries:", [p.name for p in kids[:10]])

    class_dirs = [p for p in kids if p.is_dir()]
    print("Dir count:", len(class_dirs))
    print("Dir names:", [p.name for p in class_dirs[:20]])

    if class_dirs:
        d = class_dirs[0]
        inside = list(d.iterdir())
        print(f"Inside first dir '{d.name}':", len(inside))
        print("First 10 inside:", [p.name for p in inside[:10]])
        # Count image-like files (common extensions)
        exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        img_files = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in exts]
        print("Image files found (rglob) in first dir:", len(img_files))

inspect(train_src, "TRAIN")
inspect(test_src, "TEST")
