"""
Simple People Counting with YOLO26.
YOLO-only approach optimized for CPU performance.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

import sys
# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.detection.person_detector import PersonDetector
from src.fusion.crowd_analyzer import CrowdAnalyzer


VIDEO_PATH = Path("data/samples/crowd4.mp4")
MODEL_NAME = "models/crowd_detect_v3.pt"  # Fine-tuned YOLO26 on mall dataset
WINDOW_NAME = "People Count Detection"
MAX_DISPLAY_WIDTH = 1280
MAX_DISPLAY_HEIGHT = 720
CONFIDENCE_THRESHOLD = 0.25  # Slightly higher for CPU performance
IOU_THRESHOLD = 0.50
INFERENCE_IMAGE_SIZE = 512  # Smaller for faster CPU inference
PROCESS_EVERY_N_FRAMES = 1  # Process every frame for stability
SMOOTHING_WINDOW = 5  # Average counts over last N frames


def resize_for_display(frame):
    height, width = frame.shape[:2]
    scale = min(MAX_DISPLAY_WIDTH / width, MAX_DISPLAY_HEIGHT / height, 1.0)

    if scale == 1.0:
        return frame

    display_width = int(width * scale)
    display_height = int(height * scale)
    return cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_AREA)


def parse_args():
    parser = argparse.ArgumentParser(description="Run simple people counting with YOLO26.")
    parser.add_argument("--video", type=Path, default=VIDEO_PATH, help="Path to the video file.")
    parser.add_argument("--model", "--detector", dest="model", default=MODEL_NAME, help="YOLO crowd detector path/name.")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD, help="YOLO confidence threshold.")
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD, help="YOLO IOU threshold.")
    parser.add_argument("--imgsz", type=int, default=INFERENCE_IMAGE_SIZE, help="YOLO inference image size (smaller = faster on CPU).")
    parser.add_argument(
        "--frame-step",
        type=int,
        default=PROCESS_EVERY_N_FRAMES,
        help="Run YOLO every N frames. Higher is faster but less smooth.",
    )
    parser.add_argument(
        "--hide-boxes",
        action="store_true",
        help="Hide detection bounding boxes (show only count).",
    )
    return parser.parse_args()


def draw_people_count_box(frame, count):
    """
    Draw a horizontal box at bottom right with big white letters showing people count.
    """
    height, width = frame.shape[:2]

    # Box dimensions
    box_width = 450
    box_height = 140
    margin = 20

    # Position at bottom right
    x1 = width - box_width - margin
    y1 = height - box_height - margin
    x2 = width - margin
    y2 = height - margin

    # Draw semi-transparent black background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Draw white border
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)

    # Draw "People Count" label
    font_scale = 0.7
    thickness = 2
    label_y = y1 + 35
    cv2.putText(
        frame,
        "People Count",
        (x1 + 20, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
    )

    # Draw the count (big font)
    count_font_scale = 2.0
    count_thickness = 4
    count_y = y1 + 90
    cv2.putText(
        frame,
        str(count),
        (x1 + 20, count_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        count_font_scale,
        (255, 255, 255),
        count_thickness,
    )

    return frame


def main():
    args = parse_args()

    if not args.video.exists():
        raise FileNotFoundError(
            f"Video not found: {args.video}. Add your sample video there first."
        )

    frame_step = max(args.frame_step, 1)

    # Initialize YOLO detector (crowd_detect_v3 - fine-tuned on mall dataset)
    detector = PersonDetector(
        model_path=args.model,
        confidence=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
    )

    # Initialize crowd analyzer
    analyzer = CrowdAnalyzer()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    frame_index = 0
    last_results = None

    # Temporal smoothing for stable counts
    from collections import deque
    count_history = deque(maxlen=SMOOTHING_WINDOW)

    print(f"Starting video processing...")
    print(f"Model: {args.model}")
    print(f"Image size: {args.imgsz}")
    print(f"Process every {frame_step} frames")
    print(f"Smoothing window: {SMOOTHING_WINDOW} frames")
    print(f"Hide boxes: {args.hide_boxes}")
    print("Press 'q' to quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        should_process_frame = frame_index % frame_step == 0 or last_results is None
        if should_process_frame:
            last_results = detector.detect(frame)

        results = last_results
        yolo_count = len(results.boxes) if results.boxes is not None else 0

        # Analyze to get final count
        analysis = analyzer.analyze(yolo_count=yolo_count)

        # Temporal smoothing for stable count
        count_history.append(analysis["people_count"])
        smoothed_count = int(round(sum(count_history) / len(count_history)))
        analysis["people_count"] = smoothed_count

        # Annotate frame with detections (unless boxes are hidden)
        if args.hide_boxes:
            annotated = frame.copy()
        else:
            annotated = results.plot()

        # Draw people count box
        annotated = draw_people_count_box(
            annotated,
            analysis["people_count"],
        )

        cv2.imshow(WINDOW_NAME, resize_for_display(annotated))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_index += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
