from pathlib import Path

for split in ["train", "val", "test"]:
    for cls in ["TUM", "NON"]:
        print(split, cls, len(list((Path("crc_binary") / split / cls).glob("*"))))
