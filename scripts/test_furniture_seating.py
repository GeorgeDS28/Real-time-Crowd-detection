"""
Test script for Step 1: Furniture & Chair Occupancy Module (Space Branch).
CPU-Optimized with Single-Pass Inference (People + Chairs in 1 forward pass),
Resolution Tuning (imgsz=320), Frame-Skipping, and IoU Overlap Reasoning.

Usage:
    .\\.venv\\Scripts\\python.exe scripts/test_furniture_seating.py --video data/samples/classroom.mp4 --imgsz 320 --conf 0.35
"""

import argparse
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

DEFAULT_VIDEO = PROJECT_ROOT / "data" / "samples" / "classroom.mp4"
OUTPUT_DEMO = PROJECT_ROOT / "data" / "samples" / "furniture_seating_demo.png"

# COCO class IDs: 0 = person, 56 = chair, 57 = couch
SEAT_CLASS_IDS = [56, 57]
TARGET_CLASSES = [0, 56, 57]


def parse_args():
    parser = argparse.ArgumentParser(description="CPU-Tuned Furniture Seating & Occupancy")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Video path")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="YOLO model path")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=320, help="CPU resolution (e.g., 320, 416)")
    parser.add_argument("--frame-step", type=int, default=2, help="Process every Nth frame for smooth FPS")
    parser.add_argument("--iou-thresh", type=float, default=0.20, help="IoU threshold to mark chair as occupied")
    parser.add_argument("--save-demo", action="store_true", default=True, help="Save demo snapshot")
    return parser.parse_args()


def compute_iou(box1, box2):
    """Computes standard IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0

    area1 = max(1, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(1, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def check_chair_occupied(chair_box, person_boxes, iou_thresh=0.20):
    """
    Checks if a chair is occupied by any detected person.
    Also checks vertical overlap (person sitting on chair).
    """
    cx1, cy1, cx2, cy2 = chair_box
    c_area = max(1, (cx2 - cx1) * (cy2 - cy1))

    for pb in person_boxes:
        # Standard IoU check
        if compute_iou(chair_box, pb) >= iou_thresh:
            return True, compute_iou(chair_box, pb)

        # Intersection over chair area check (catches sitting people whose body covers chair)
        ix1 = max(cx1, pb[0])
        iy1 = max(cy1, pb[1])
        ix2 = min(cx2, pb[2])
        iy2 = min(cy2, pb[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if (inter / c_area) >= iou_thresh:
            return True, round(inter / c_area, 2)

    return False, 0.0


def draw_hud(frame, people_count, total_chairs, occ_chairs, free_chairs, fps):
    h, w = frame.shape[:2]
    pw, ph = 400, 160
    x1, y1 = max(10, w - pw - 15), max(10, h - ph - 15)
    x2, y2 = w - 15, h - 15

    cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    lines = [
        ("Seating & Space Branch", f"CPU Active ({fps:.1f} FPS)", (0, 255, 255)),
        ("People Detected", str(people_count), (255, 255, 255)),
        ("Total Chairs Found", str(total_chairs), (200, 200, 200)),
        ("Occupied Chairs", f"{occ_chairs} (Skipped)", (0, 0, 255)),
        ("Free Usable Chairs", f"{free_chairs} (+{free_chairs} Seating Cap)", (0, 255, 0)),
    ]

    y = y1 + 24
    for label, val, color in lines:
        cv2.putText(frame, f"{label}: {val}", (x1 + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        y += 24


def main():
    args = parse_args()

    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    print("==================================================================")
    print("   CrowdSpaceNet Step 1: CPU-Optimized Furniture Occupancy        ")
    print("==================================================================")
    print(f"Video:       {args.video}")
    print(f"Model:       {args.model} (Single-Pass: People + Chairs)")
    print(f"Resolution:  {args.imgsz}x{args.imgsz} (CPU Optimized)")
    print(f"Frame-Step:  Process every {args.frame_step} frames")
    print(f"IoU Thresh:  {args.iou_thresh}")
    print("Press 'q' in the window to stop.")
    print("==================================================================")

    model = YOLO(args.model)
    window_name = "CrowdSpaceNet - Step 1: Chair Occupancy & Space Branch"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    saved_snapshot = False
    frame_idx = 0
    fps = 0.0

    last_persons = []
    last_seats = []
    t_prev = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        should_process = (frame_idx % args.frame_step == 0) or (frame_idx == 0)

        if should_process:
            t0 = time.perf_counter()

            # SINGLE-PASS INFERENCE: Detect people (0), chairs (56), couches (57) in ONE call
            results = model(
                frame,
                classes=TARGET_CLASSES,
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )[0]

            person_boxes = []
            seat_boxes = []

            if results.boxes is not None and len(results.boxes) > 0:
                for b in results.boxes:
                    cls_id = int(b.cls.item())
                    box = [int(v) for v in b.xyxy.cpu().numpy()[0]]
                    conf = float(b.conf.item())

                    if cls_id == 0:
                        person_boxes.append(box)
                    elif cls_id in SEAT_CLASS_IDS:
                        name = "couch" if cls_id == 57 else "chair"
                        seat_boxes.append((box, name, conf))

            last_persons = person_boxes
            last_seats = seat_boxes

            t1 = time.perf_counter()
            dt = t1 - t0
            fps = 1.0 / dt if dt > 0 else 0.0

        # Draw Person Bounding Boxes (Blue)
        for pb in last_persons:
            cv2.rectangle(frame, (pb[0], pb[1]), (pb[2], pb[3]), (255, 120, 0), 2)
            cv2.putText(frame, "person", (pb[0], max(15, pb[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1)

        # Classify and Draw Chairs: Red if Occupied, Green/Cyan if Free
        occ_count = 0
        free_count = 0

        for seat_box, name, conf in last_seats:
            occupied, overlap = check_chair_occupied(seat_box, last_persons, iou_thresh=args.iou_thresh)

            if occupied:
                occ_count += 1
                color = (0, 0, 255)  # Red (Occupied / Skip)
                label = f"{name} [OCC]"
            else:
                free_count += 1
                color = (0, 255, 0)  # Green (Free / +1 Space)
                label = f"{name} [FREE +1]"

            cv2.rectangle(frame, (seat_box[0], seat_box[1]), (seat_box[2], seat_box[3]), color, 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (seat_box[0], max(15, seat_box[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        # Draw HUD
        draw_hud(frame, len(last_persons), len(last_seats), occ_count, free_count, fps)

        # Save snapshot
        if not saved_snapshot and args.save_demo and len(last_seats) > 0:
            cv2.imwrite(str(OUTPUT_DEMO), frame)
            print(f"[Snapshot Saved] {OUTPUT_DEMO}")
            print(f"-> People: {len(last_persons)} | Chairs: {len(last_seats)} (Occupied: {occ_count}, Free: {free_count})")
            saved_snapshot = True

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Done!")


if __name__ == "__main__":
    main()
