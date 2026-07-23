#create_usable_mask.py



from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


IMAGE_PATH = Path("data/samples/classroom_reference.png")
MASK_PATH = Path("data/samples/usable_mask.png")
OVERLAY_PATH = Path("data/samples/usable_mask_overlay.png")
REFERENCE_WIDTH = 2048
REFERENCE_HEIGHT = 1024


def scaled_polygon(points, width, height):
    return [
        (
            int(x * width / REFERENCE_WIDTH),
            int(y * height / REFERENCE_HEIGHT),
        )
        for x, y in points
    ]


def main():
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Could not read {IMAGE_PATH}")

    image = Image.open(IMAGE_PATH).convert("RGB")
    width, height = image.size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    central_floor = [
        (520, 1023),
        (1540, 1023),
        (1485, 820),
        (1380, 655),
        (1245, 555),
        (1135, 510),
        (1000, 505),
        (850, 545),
        (690, 660),
        (585, 825),
    ]
    left_front_aisle = [
        (520, 620),
        (845, 555),
        (935, 515),
        (825, 500),
        (610, 545),
        (420, 595),
    ]
    right_front_aisle = [
        (1160, 515),
        (1265, 555),
        (1510, 625),
        (1660, 590),
        (1415, 525),
        (1245, 500),
    ]

    for polygon in (central_floor, left_front_aisle, right_front_aisle):
        draw.polygon(scaled_polygon(polygon, width, height), fill=255)

    teacher_desk = [
        (875, 360),
        (1185, 360),
        (1205, 510),
        (875, 515),
    ]
    draw.polygon(scaled_polygon(teacher_desk, width, height), fill=0)
    mask.save(MASK_PATH)

    image_array = np.array(image)
    mask_array = np.array(mask)
    green = np.zeros_like(image_array)
    green[:, :, 1] = 255
    highlight = (image_array * 0.65 + green * 0.35).astype(np.uint8)
    overlay_array = np.where(mask_array[:, :, None] > 0, highlight, image_array)
    Image.fromarray(overlay_array).save(OVERLAY_PATH)

    usable_ratio = np.count_nonzero(mask_array) / mask_array.size
    print(f"Saved {MASK_PATH}")
    print(f"Saved {OVERLAY_PATH}")
    print(f"Image size: {width}x{height}")
    print(f"Usable ratio: {usable_ratio:.3f}")


if __name__ == "__main__":
    main()
