import random
import shutil
from pathlib import Path

def split_dataset(
    src_root: str = "dataset_raw",
    out_root: str = "data",
    train_ratio: float = 0.70,
    val_ratio: float = 0.30,
    seed: int = 42,
    exts=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"),
):
    random.seed(seed)

    src_root = Path(src_root)
    out_root = Path(out_root)

    classes = ["benign", "malign"]
    for split in ["train", "val"]:
        for cls in classes:
            (out_root / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in classes:
        src_cls = src_root / cls
        if not src_cls.exists():
            raise FileNotFoundError(f"Missing folder: {src_cls}")

        files = [p for p in src_cls.iterdir() if p.is_file() and p.suffix.lower() in exts]
        if not files:
            raise RuntimeError(f"No valid images found in {src_cls}")

        random.shuffle(files)
        n = len(files)
        n_train = int(n * train_ratio)

        train_files = files[:n_train]
        val_files = files[n_train:]

        def copy_files(split_name, items):
            for p in items:
                dst = out_root / split_name / cls / p.name
                if dst.exists():
                    dst = dst.with_stem(dst.stem + f"_{random.randint(1000,9999)}")
                shutil.copy2(p, dst)

        copy_files("train", train_files)
        copy_files("val", val_files)

        print(f"{cls}: total={n}, train={len(train_files)}, val={len(val_files)}")

    print("\n✅ Done. Images copied to data/train and data/val.")

if __name__ == "__main__":
    split_dataset()
