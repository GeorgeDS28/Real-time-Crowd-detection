"""
Prepare a unified dataset manifest for CrowdSpaceNet.

The script combines:
- Classroom images with count labels from labels.csv
- Mall images with YOLO-format person labels
- Corridor images with real floor masks when available
- Optional SegFormer pseudo-masks for images without real masks
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED_ROOT / "dataset_manifest.csv"
PSEUDO_MASK_ROOT = PROCESSED_ROOT / "masks" / "pseudo_segformer"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MASK_DIR_NAMES = {
    "mask",
    "masks",
    "label",
    "labels",
    "ground_truth",
    "groundtruth",
    "gt",
    "floor_mask",
    "floor_masks",
    "segmentation",
    "segmentation_mask",
    "segmentation_masks",
}


@dataclass
class ManifestRow:
    image_path: Path
    scene_type: str
    person_label_path: Path | None = None
    space_mask_path: Path | None = None
    mask_source: str = "missing"
    person_count: int | None = None
    split: str = "unassigned"
    notes: str = ""

    def as_csv_row(self) -> dict[str, str]:
        return {
            "image_path": rel(self.image_path),
            "person_label_path": rel(self.person_label_path),
            "space_mask_path": rel(self.space_mask_path),
            "scene_type": self.scene_type,
            "mask_source": self.mask_source,
            "person_count": "" if self.person_count is None else str(self.person_count),
            "split": self.split,
            "notes": self.notes,
        }


def rel(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def iter_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_classroom_counts(csv_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not csv_path.exists():
        return counts

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            filename = Path(row.get("filename", "")).name
            total = row.get("total")
            if not filename or total in (None, ""):
                continue
            try:
                counts[filename] = int(float(total))
            except ValueError:
                continue
    return counts


def find_mall_label(image_path: Path) -> Path | None:
    candidates = [
        image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
        image_path.parent / "labels" / f"{image_path.stem}.txt",
        image_path.parent / f"{image_path.stem}.txt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def count_yolo_labels(label_path: Path | None) -> int | None:
    if label_path is None or not label_path.exists():
        return None
    with label_path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def find_corridor_mask_dirs(corridor_root: Path) -> list[Path]:
    if not corridor_root.exists():
        return []
    return [
        path
        for path in corridor_root.rglob("*")
        if path.is_dir()
        and path.name.lower() in MASK_DIR_NAMES
        and path.name.lower() != "raw_image"
    ]


def find_matching_mask(image_path: Path, mask_dirs: list[Path]) -> Path | None:
    candidates = [
        image_path.name,
        f"{image_path.stem}_mask{image_path.suffix}",
        f"{image_path.stem}_floor{image_path.suffix}",
        f"{image_path.stem}.png",
    ]
    for mask_dir in mask_dirs:
        for candidate in candidates:
            mask_path = mask_dir / candidate
            if mask_path.exists():
                return mask_path
    return None


def build_manifest() -> list[ManifestRow]:
    rows: list[ManifestRow] = []

    classroom_root = RAW_ROOT / "Classroom"
    classroom_counts = load_classroom_counts(classroom_root / "labels.csv")
    for image_path in iter_images(classroom_root):
        rows.append(
            ManifestRow(
                image_path=image_path,
                scene_type="classroom",
                person_count=classroom_counts.get(image_path.name),
                notes="classroom_csv_count" if image_path.name in classroom_counts else "",
            )
        )

    mall_root = RAW_ROOT / "Mall"
    for split_dir in ["train", "valid", "val", "test"]:
        split_path = mall_root / split_dir
        if not split_path.exists():
            continue
        split_images = split_path / "images" if (split_path / "images").exists() else split_path
        split_name = "val" if split_dir == "valid" else split_dir
        for image_path in iter_images(split_images):
            if "labels" in image_path.parts:
                continue
            label_path = find_mall_label(image_path)
            rows.append(
                ManifestRow(
                    image_path=image_path,
                    scene_type="mall",
                    person_label_path=label_path,
                    person_count=count_yolo_labels(label_path),
                    split=split_name,
                    notes=f"official_{split_name}_split" if label_path else "missing_yolo_label",
                )
            )

    corridor_root = RAW_ROOT / "Corridor"
    corridor_image_root = corridor_root / "raw_image"
    corridor_mask_dirs = find_corridor_mask_dirs(corridor_root)
    for image_path in iter_images(corridor_image_root):
        mask_path = find_matching_mask(image_path, corridor_mask_dirs)
        rows.append(
            ManifestRow(
                image_path=image_path,
                scene_type="corridor",
                space_mask_path=mask_path,
                mask_source="real" if mask_path else "missing",
                notes="real_corridor_mask" if mask_path else "corridor_mask_not_found",
            )
        )

    return rows


def load_segmentor():
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.segmentation.usable_space_segmentor import UsableSpaceSegmentor

    return UsableSpaceSegmentor()


def generate_pseudo_masks(rows: list[ManifestRow], max_per_scene: int | None) -> int:
    targets = [
        row
        for row in rows
        if row.space_mask_path is None and row.scene_type in {"classroom", "mall"}
    ]

    if max_per_scene is not None:
        limited: list[ManifestRow] = []
        scene_counts: dict[str, int] = {}
        for row in targets:
            used = scene_counts.get(row.scene_type, 0)
            if used >= max_per_scene:
                continue
            scene_counts[row.scene_type] = used + 1
            limited.append(row)
        targets = limited

    if not targets:
        return 0

    segmentor = load_segmentor()
    written = 0

    for row in tqdm(targets, desc="Generating SegFormer pseudo-masks"):
        image = cv2.imread(str(row.image_path))
        if image is None:
            row.notes = append_note(row.notes, "image_read_failed")
            continue

        _, floor_mask = segmentor.segment(image)
        output_dir = PSEUDO_MASK_ROOT / row.scene_type
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{row.image_path.stem}.png"

        if cv2.imwrite(str(output_path), floor_mask):
            row.space_mask_path = output_path
            row.mask_source = "pseudo_segformer"
            row.notes = append_note(row.notes, "pseudo_mask_generated")
            written += 1
        else:
            row.notes = append_note(row.notes, "pseudo_mask_write_failed")

    return written


def append_note(existing: str, note: str) -> str:
    if not existing:
        return note
    if note in existing.split(";"):
        return existing
    return f"{existing};{note}"


def assign_splits(rows: list[ManifestRow]) -> None:
    scene_index: dict[str, int] = {}
    for row in rows:
        if row.split != "unassigned":
            continue
        index = scene_index.get(row.scene_type, 0)
        scene_index[row.scene_type] = index + 1

        bucket = index % 10
        if bucket < 7:
            row.split = "train"
        elif bucket < 9:
            row.split = "val"
        else:
            row.split = "test"


def write_manifest(rows: list[ManifestRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_path",
        "person_label_path",
        "space_mask_path",
        "scene_type",
        "mask_source",
        "person_count",
        "split",
        "notes",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.as_csv_row())


def print_summary(rows: list[ManifestRow], pseudo_written: int, output_path: Path) -> None:
    print(f"Manifest: {rel(output_path)}")
    print(f"Total rows: {len(rows)}")
    print(f"Pseudo-masks generated: {pseudo_written}")
    print()

    for scene in sorted({row.scene_type for row in rows}):
        scene_rows = [row for row in rows if row.scene_type == scene]
        real_masks = sum(1 for row in scene_rows if row.mask_source == "real")
        pseudo_masks = sum(1 for row in scene_rows if row.mask_source == "pseudo_segformer")
        missing_masks = sum(1 for row in scene_rows if not row.space_mask_path)
        person_labels = sum(1 for row in scene_rows if row.person_label_path)
        count_labels = sum(1 for row in scene_rows if row.person_count is not None)
        print(
            f"{scene}: rows={len(scene_rows)}, real_masks={real_masks}, "
            f"pseudo_masks={pseudo_masks}, missing_masks={missing_masks}, "
            f"person_label_files={person_labels}, count_labels={count_labels}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generate-pseudo-masks",
        action="store_true",
        help="Generate SegFormer pseudo-masks for classroom and mall images.",
    )
    parser.add_argument(
        "--max-pseudo-per-scene",
        type=int,
        default=30,
        help="Maximum pseudo-masks to generate per scene. Use -1 for all.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=MANIFEST_PATH,
        help="Output CSV manifest path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_manifest()
    assign_splits(rows)

    max_per_scene = None if args.max_pseudo_per_scene < 0 else args.max_pseudo_per_scene
    pseudo_written = 0
    if args.generate_pseudo_masks:
        pseudo_written = generate_pseudo_masks(rows, max_per_scene)

    write_manifest(rows, args.output)
    print_summary(rows, pseudo_written, args.output)


if __name__ == "__main__":
    main()
