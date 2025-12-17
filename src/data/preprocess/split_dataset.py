# src/data/preprocess/split_dataset.py

import os
import random
import shutil
from tqdm import tqdm
from src.config.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, CLASSES

SPLIT = {"train": 0.7, "val": 0.15, "test": 0.15} # 70% train, 15% val, 15% test
random.seed(42)

def prepare_dirs():
    for split in SPLIT:
        for cls in CLASSES:
            os.makedirs(
                os.path.join(PROCESSED_DATA_DIR, split, cls),
                exist_ok=True
            )

def split_dataset():
    """Split dataset into train, validation, and test sets."""
    prepare_dirs()

    for cls in CLASSES:
        cls_dir = os.path.join(RAW_DATA_DIR, cls)
        files = os.listdir(cls_dir)
        random.shuffle(files)

        n = len(files)
        t1 = int(n * SPLIT["train"])
        t2 = t1 + int(n * SPLIT["val"])

        for i, f in enumerate(tqdm(files, desc=f"Splitting {cls}")):
            src = os.path.join(cls_dir, f)

            if i < t1:
                split = "train"
            elif i < t2:
                split = "val"
            else:
                split = "test"

            dst = os.path.join(PROCESSED_DATA_DIR, split, cls, f)
            shutil.copy(src, dst)

if __name__ == "__main__":
    split_dataset()
    print("✅ Dataset preprocessing complete")