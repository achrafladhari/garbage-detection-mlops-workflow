import os
import shutil
from pathlib import Path

from PIL import Image
from roboflow import Roboflow
from dotenv import load_dotenv

# =====================
# LOAD ENV (.env)
# =====================
load_dotenv()
API_KEY = os.getenv("ROBOFLOW_API_KEY")
if not API_KEY:
    raise SystemExit("❌ ROBOFLOW_API_KEY introuvable. Mets-le dans .env : ROBOFLOW_API_KEY=...")

# =====================
# CONFIG ROBOFLOW
# =====================
WORKSPACE = "temp-rtxbk"
PROJECT   = "tiny-garbage-z2llp"
VERSION   = 2

# =====================
# OUTPUT DATASET
# =====================
OUT_DIR   = Path("data/tiny_garbage")
RESIZE_TO = 320

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def ensure_dirs():
    for split in ["train", "val", "test"]:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def resize_save(src: Path, dst: Path):
    img = Image.open(src).convert("RGB")
    img = img.resize((RESIZE_TO, RESIZE_TO))
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, quality=92)


def remap_label_to_single_class(src_lbl: Path, dst_lbl: Path):
    """
    Remap toutes les classes -> 0 (single classe 'garbage').
    Format YOLO: cls x y w h
    """
    out_lines = []
    for ln in src_lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 5:
            continue
        parts[0] = "0"
        out_lines.append(" ".join(parts))

    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")


def main():
    ensure_dirs()

    # Nettoyer l'ancien dataset final si présent (recommandé)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    ensure_dirs()

    print("⬇️ Téléchargement Roboflow dataset (YOLOv8)...")
    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download("yolov8")

    root = Path(dataset.location)

    # Roboflow utilise: train / valid / test
    splits = {
        "train": root / "train",
        "val":   root / "valid",
        "test":  root / "test",
    }

    counts = {}
    for split, src_dir in splits.items():
        img_dir = src_dir / "images"
        lbl_dir = src_dir / "labels"

        if not img_dir.exists() or not lbl_dir.exists():
            raise SystemExit(f"❌ Split introuvable: {split} (attendu {img_dir} et {lbl_dir})")

        n = 0
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            dst_img = OUT_DIR / "images" / split / f"{img_path.stem}.jpg"
            dst_lbl = OUT_DIR / "labels" / split / f"{img_path.stem}.txt"

            resize_save(img_path, dst_img)
            remap_label_to_single_class(lbl_path, dst_lbl)
            n += 1

        counts[split] = n

    print(f"✅ Dataset prêt dans {OUT_DIR}")
    print("Images copiées:")
    print(" - train:", counts.get("train", 0))
    print(" - val  :", counts.get("val", 0))
    print(" - test :", counts.get("test", 0))


if __name__ == "__main__":
    main()
