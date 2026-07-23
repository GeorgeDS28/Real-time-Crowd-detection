# extract_video_frame.py
from pathlib import Path

import cv2


VIDEO_PATH = Path("data/samples/crowd3.mp4")
OUTPUT_PATH = Path("data/samples/crowd3_reference.png")
FRAME_NUMBER = 0


def main():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUMBER)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise RuntimeError(f"Could not read frame {FRAME_NUMBER} from {VIDEO_PATH}")

    cv2.imwrite(str(OUTPUT_PATH), frame)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
