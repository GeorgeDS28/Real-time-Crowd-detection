#draw_usable_mask.py

from pathlib import Path

import cv2
import numpy as np


IMAGE_PATH = Path("data/samples/crowd3_reference.png")
MASK_PATH = Path("data/samples/crowd3_usable_mask.png")
OVERLAY_PATH = Path("data/samples/crowd3_usable_mask_overlay.png")
WINDOW_NAME = "Draw usable space mask"
DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720


points = []
scale = 1.0
image = None
display_image = None


def resize_for_display(frame):
    height, width = frame.shape[:2]
    resize_scale = min(DISPLAY_MAX_WIDTH / width, DISPLAY_MAX_HEIGHT / height, 1.0)

    if resize_scale == 1.0:
        return frame.copy(), 1.0

    display_width = int(width * resize_scale)
    display_height = int(height * resize_scale)
    resized = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_AREA)
    return resized, resize_scale


def draw_preview():
    preview = display_image.copy()

    if len(points) > 0:
        display_points = [
            (int(x * scale), int(y * scale))
            for x, y in points
        ]

        for point in display_points:
            cv2.circle(preview, point, 4, (0, 255, 255), -1)

        for i in range(1, len(display_points)):
            cv2.line(preview, display_points[i - 1], display_points[i], (0, 255, 255), 2)

        if len(display_points) >= 3:
            polygon = np.array([display_points], dtype=np.int32)
            fill = preview.copy()
            cv2.fillPoly(fill, polygon, (0, 255, 0))
            preview = cv2.addWeighted(preview, 0.75, fill, 0.25, 0)

    instructions = "Click usable-space boundary | s=save | u=undo | c=clear | q=quit"
    cv2.rectangle(preview, (10, 10), (940, 48), (20, 20, 20), -1)
    cv2.putText(
        preview,
        instructions,
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return preview


def mouse_callback(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    original_x = int(x / scale)
    original_y = int(y / scale)
    points.append((original_x, original_y))


def save_mask():
    if len(points) < 3:
        print("Need at least 3 points before saving.")
        return

    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.array([points], dtype=np.int32)
    cv2.fillPoly(mask, polygon, 255)
    cv2.imwrite(str(MASK_PATH), mask)

    green = np.zeros_like(image)
    green[:, :, 1] = 255
    highlight = cv2.addWeighted(image, 0.70, green, 0.30, 0)
    overlay = np.where(mask[:, :, None] > 0, highlight, image)
    cv2.imwrite(str(OVERLAY_PATH), overlay)

    usable_ratio = np.count_nonzero(mask) / mask.size
    print(f"Saved {MASK_PATH}")
    print(f"Saved {OVERLAY_PATH}")
    print(f"Usable ratio: {usable_ratio:.3f}")


def main():
    global image, display_image, scale

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Reference image not found: {IMAGE_PATH}. "
            "Run scripts/extract_video_frame.py first."
        )

    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

    display_image, scale = resize_for_display(image)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    while True:
        cv2.imshow(WINDOW_NAME, draw_preview())
        key = cv2.waitKey(20) & 0xFF

        if key == ord("s"):
            save_mask()
        elif key == ord("u") and points:
            points.pop()
        elif key == ord("c"):
            points.clear()
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
