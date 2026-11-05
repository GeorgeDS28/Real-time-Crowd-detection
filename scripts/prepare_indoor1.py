"""
Prepare Indoor1 dataset for YOLO training:
1. Sanitizes all bounding boxes from (x1, y1, -w, -h) to standard YOLO (xc, yc, w, h).
2. Generates train.txt (80%) and val.txt (20%) file lists.
3. Creates configs/indoor1_crowd.yaml.
"""

from pathlib import Path
import random
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDOOR1_DIR = PROJECT_ROOT / "datasets" / "Indoor1"
IMAGES_DIR = INDOOR1_DIR / "images"
LABELS_DIR = INDOOR1_DIR / "labels"
BACKUP_DIR = INDOOR1_DIR / "labels_raw_backup"
CONFIGS_DIR = PROJECT_ROOT / "configs"


def convert_line(line: str) -> str | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        cls_id = int(float(parts[0]))
        x1 = float(parts[1])
        y1 = float(parts[2])
        w = abs(float(parts[3]))
        h = abs(float(parts[4]))

        xc = max(0.0, min(1.0, x1 + w / 2.0))
        yc = max(0.0, min(1.0, y1 + h / 2.0))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        if w <= 0.001 or h <= 0.001:
            return None

        return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"
    except (ValueError, IndexError):
        return None


def sanitize_labels():
    if not BACKUP_DIR.exists():
        print(f"Creating raw label backup to {BACKUP_DIR.name}...")
        shutil.copytree(LABELS_DIR, BACKUP_DIR)

    files = list(LABELS_DIR.glob("*.txt"))
    print(f"Sanitizing {len(files)} Indoor1 label files...")
    total_boxes = 0
    for f in files:
        lines = f.read_text(encoding="utf-8").splitlines()
        new_lines = []
        for l in lines:
            c = convert_line(l)
            if c:
                new_lines.append(c)
                total_boxes += 1
        f.write_text("".join(new_lines), encoding="utf-8")
    print(f"Sanitization complete: {total_boxes} valid boxes formatted.")


def create_train_val_split():
    images = sorted(list(IMAGES_DIR.glob("*.jpg")))
    print(f"Total Indoor1 images found: {len(images)}")

    random.seed(42)
    shuffled = images.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * 0.8)
    train_imgs = shuffled[:split_idx]
    val_imgs = shuffled[split_idx:]

    train_txt = INDOOR1_DIR / "train.txt"
    val_txt = INDOOR1_DIR / "val.txt"

    train_txt.write_text("\n".join(p.as_posix() for p in train_imgs), encoding="utf-8")
    val_txt.write_text("\n".join(p.as_posix() for p in val_imgs), encoding="utf-8")

    print(f"Train split: {len(train_imgs)} images saved to {train_txt.name}")
    print(f"Val split:   {len(val_imgs)} images saved to {val_txt.name}")


def create_yaml_config():
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    yaml_path = CONFIGS_DIR / "indoor1_crowd.yaml"

    content = f"""# YOLO Crowd Dataset Configuration for Indoor1
path: {INDOOR1_DIR.as_posix()}
train: train.txt
val: val.txt

nc: 1
names:
  0: person
"""
    yaml_path.write_text(content, encoding="utf-8")
    print(f"Created YOLO dataset configuration at: {yaml_path}")


def main():
    print("=== Preparing Indoor1 Dataset for YOLO Training ===")
    sanitize_labels()
    create_train_val_split()
    create_yaml_config()
    print("\nIndoor1 is 100% ready for training!")


if __name__ == "__main__":
    main()
