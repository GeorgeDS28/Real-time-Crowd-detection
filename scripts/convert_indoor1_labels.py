"""
Convert Indoor1 bounding box labels from (x1, y1, -w, -h) to standard YOLO format (class, xc, yc, w, h).
"""

from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDOOR1_DIR = PROJECT_ROOT / "datasets" / "Indoor1"
LABELS_DIR = INDOOR1_DIR / "labels"
BACKUP_DIR = INDOOR1_DIR / "labels_raw_backup"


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

        # Convert top-left (x1, y1) and (w, h) to normalized center (xc, yc, w, h)
        xc = max(0.0, min(1.0, x1 + w / 2.0))
        yc = max(0.0, min(1.0, y1 + h / 2.0))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        if w <= 0.001 or h <= 0.001:
            return None

        return f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"
    except (ValueError, IndexError):
        return None


def main():
    if not LABELS_DIR.exists():
        print(f"Error: Labels directory not found at {LABELS_DIR}")
        return

    # Create backup once
    if not BACKUP_DIR.exists():
        print(f"Creating backup of original labels to {BACKUP_DIR.name}...")
        shutil.copytree(LABELS_DIR, BACKUP_DIR)
        print("Backup created successfully.")

    files = list(LABELS_DIR.glob("*.txt"))
    print(f"Found {len(files)} label files to convert in Indoor1...")

    converted_count = 0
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
        converted_count += 1

    print(f"Done! Successfully converted {converted_count} files ({total_boxes} total bounding boxes) to standard YOLO format.")


if __name__ == "__main__":
    main()
