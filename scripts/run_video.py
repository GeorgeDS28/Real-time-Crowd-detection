#run_video.py


import argparse
from pathlib import Path

import cv2
import numpy as np
#from ultralytics import YOLO already imported in person_detector.py





import sys
# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

#adding this in top This tells Python:
# "Also search for modules in the project root."





from src.detection.person_detector import PersonDetector
from src.detection.posture_classifier import PostureClassifier
from src.fusion.crowd_analyzer import CrowdAnalyzer
from src.segmentation.usable_space_detector import UsableSpaceDetector


VIDEO_PATH = Path("data/samples/crowd3.mp4")
MASK_PATH = Path("data/samples/crowd3_usable_mask.png")
MODEL_NAME = "yolo26n.pt"
SPACE_WEIGHTS = Path("models/usable_space_v1.pt")
WINDOW_NAME = "CrowdSpaceNet Real-Time Analysis"
MAX_DISPLAY_WIDTH = 1280
MAX_DISPLAY_HEIGHT = 720
CONFIDENCE_THRESHOLD = 0.20
IOU_THRESHOLD = 0.50
INFERENCE_IMAGE_SIZE = 960
PROCESS_EVERY_N_FRAMES = 3
FREE_SPACE_OVERLAY_ALPHA = 0.16
AUTO_MASK_COLOR_TOLERANCE = 28

# Set this if you know the real-world floor area visible in the video.
# Example: if the camera view covers about 120 square metres, use 120.0.
TOTAL_AREA_SQM = None


def get_crowd_level(occupied_usable_ratio):
    if occupied_usable_ratio >= 0.35:
        return "VERY HIGH", (0, 0, 255)
    if occupied_usable_ratio >= 0.24:
        return "HIGH", (0, 80, 255)
    if occupied_usable_ratio >= 0.14:
        return "MEDIUM", (0, 255, 255)
    if occupied_usable_ratio >= 0.06:
        return "LOW", (0, 255, 0)
    return "VERY LOW", (120, 255, 120)


def resize_for_display(frame):
    height, width = frame.shape[:2]
    scale = min(MAX_DISPLAY_WIDTH / width, MAX_DISPLAY_HEIGHT / height, 1.0)

    if scale == 1.0:
        return frame

    display_width = int(width * scale)
    display_height = int(height * scale)
    return cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_AREA)


def align_mask_to_frame(mask, frame_shape):
    height, width = frame_shape[:2]

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    if mask.shape[:2] == (height, width):
        return mask.astype(bool)

    return cv2.resize(
        mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def parse_args():
    parser = argparse.ArgumentParser(description="Run real-time crowd and usable-space analysis.")
    parser.add_argument("--video", type=Path, default=VIDEO_PATH, help="Path to the video file.")
    parser.add_argument("--mask", type=Path, default=MASK_PATH, help="Path to the usable-space mask image.")
    parser.add_argument("--model", default=MODEL_NAME, help="YOLO model path/name.")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD, help="YOLO confidence threshold.")
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD, help="YOLO IOU threshold.")
    parser.add_argument("--imgsz", type=int, default=INFERENCE_IMAGE_SIZE, help="YOLO inference image size.")
    parser.add_argument(
        "--frame-step",
        type=int,
        default=PROCESS_EVERY_N_FRAMES,
        help="Run YOLO every N frames. Higher is faster but less smooth.",
    )
    parser.add_argument(
        "--area-sqm",
        type=float,
        default=TOTAL_AREA_SQM,
        help="Optional real-world area covered by the frame, in square metres.",
    )
    parser.add_argument(
        "--auto-mask",
        action="store_true",
        help="Estimate usable floor space automatically from the first frame.",
    )
    parser.add_argument(
        "--save-auto-mask",
        type=Path,
        default=None,
        help="Optional path to save the automatically estimated usable-space mask.",
    )
    parser.add_argument(
        "--space-model",
        choices=["custom", "manual", "auto", "segformer"],
        default="custom",
        help="Usable-space estimation method. Default is our custom SpaceSegmenterNet V1.",
    )
    parser.add_argument(
        "--space-weights",
        type=Path,
        default=SPACE_WEIGHTS,
        help="Weights file for custom space segmenter model.",
    )
    return parser.parse_args()


def build_auto_usable_mask(frame, tolerance):
    height, width = frame.shape[:2]
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    seed_x1 = int(width * 0.35)
    seed_x2 = int(width * 0.65)
    seed_y1 = int(height * 0.55)
    seed_y2 = int(height * 0.85)
    seed_region = lab[seed_y1:seed_y2, seed_x1:seed_x2]
    floor_color = np.median(seed_region.reshape(-1, 3), axis=0)

    color_distance = np.linalg.norm(lab.astype(np.float32) - floor_color, axis=2)
    mask = color_distance < tolerance

    # The upper part of many surveillance frames contains shelves, walls, signs, or ceiling.
    mask[: int(height * 0.12), :] = False

    kernel = np.ones((9, 9), np.uint8)
    mask_uint8 = mask.astype(np.uint8) * 255
    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel)
    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    if num_labels <= 1:
        return mask

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return labels == largest_label


def save_mask_preview(frame, usable_mask, mask_path):
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(mask_path), usable_mask.astype(np.uint8) * 255)

    overlay_path = mask_path.with_name(f"{mask_path.stem}_overlay.png")
    green = np.zeros_like(frame)
    green[:, :, 1] = 255
    highlight = cv2.addWeighted(frame, 0.70, green, 0.30, 0)
    overlay = np.where(usable_mask[:, :, None], highlight, frame)
    cv2.imwrite(str(overlay_path), overlay)
    print(f"Saved auto mask: {mask_path}")
    print(f"Saved auto mask overlay: {overlay_path}")


def load_usable_mask(frame, mask_path, auto_mask, auto_mask_tolerance, save_auto_mask):
    frame_shape = frame.shape
    height, width = frame_shape[:2]

    if auto_mask:
        usable_mask = build_auto_usable_mask(frame, auto_mask_tolerance)
        if save_auto_mask is not None:
            save_mask_preview(frame, usable_mask, save_auto_mask)
        return usable_mask, "auto"

    if not mask_path.exists():
        print(
            f"Mask not found: {mask_path}. "
            "Using the full frame as usable space for this run."
        )
        return np.ones((height, width), dtype=bool), "full-frame"

    usable_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if usable_mask is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")

    usable_mask = usable_mask > 127
    usable_mask = align_mask_to_frame(usable_mask, frame_shape)

    return usable_mask, "manual"



def apply_free_space_overlay(frame, free_usable_mask):
    overlay = frame.copy()
    green = np.zeros_like(frame)
    green[:, :, 1] = 255
    highlighted = cv2.addWeighted(frame, 1 - FREE_SPACE_OVERLAY_ALPHA, green, FREE_SPACE_OVERLAY_ALPHA, 0)
    overlay[free_usable_mask] = highlighted[free_usable_mask]
    return overlay


def to_percent(ratio):
    return f"{ratio * 100:.1f}%"


def to_area(value_ratio, total_area_sqm):
    if total_area_sqm is None:
        return to_percent(value_ratio)

    return f"{value_ratio * total_area_sqm:.1f} sqm"


def draw_info_panel(frame, lines, level_color):
    frame_height, frame_width = frame.shape[:2]
    panel_width = 460
    panel_height = 210
    margin = 18
    line_height = 21
    font_scale = 0.46
    thickness = 1
    x1 = max(margin, frame_width - panel_width - margin)
    y1 = max(margin, frame_height - panel_height - margin)
    x2 = frame_width - margin
    y2 = frame_height - margin

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (20, 20, 20),
        -1,
    )
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        level_color,
        2,
    )

    y = y1 + 24
    for label, value, color in lines:
        cv2.putText(
            frame,
            f"{label}: {value}",
            (x1 + 12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
        )
        y += line_height


def main():
    args = parse_args()

    if not args.video.exists():
        raise FileNotFoundError(
            f"Video not found: {args.video}. Add your sample video there first."
        )

    frame_step = max(args.frame_step, 1)

    ##Section-A load the YOLO model
    #model = YOLO(args.model) removing this line


    detector = PersonDetector(
        model_path=args.model,
        confidence=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
    )

    analyzer = CrowdAnalyzer()
    posture_classifier = PostureClassifier()

    usable_space_detector = None
    usable_mask_source = "Unknown"

    if args.space_model == "custom":
        usable_space_detector = UsableSpaceDetector(model_type="custom", weights_path=args.space_weights)
        usable_mask_source = "SpaceSegmenterNet-V1 (Custom)"
    elif args.space_model == "segformer":
        usable_space_detector = UsableSpaceDetector(model_type="segformer")
        usable_mask_source = "SegFormer-B0 Baseline"
    elif args.space_model == "auto":
        usable_mask_source = "Color Auto-Mask"
    elif args.space_model == "manual":
        usable_mask_source = "Manual Mask"

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    usable_mask = None
    frame_index = 0
    last_results = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if usable_mask is None:
            if usable_space_detector is not None:
                usable_mask = usable_space_detector.detect(frame)
            elif args.space_model == "auto":
                usable_mask = build_auto_usable_mask(frame, args.auto_mask_tolerance)
            else:
                usable_mask, usable_mask_source = load_usable_mask(frame, args.mask, False, 28, None)

        should_process_frame = frame_index % frame_step == 0 or last_results is None
        if should_process_frame:
            last_results = detector.detect(frame)

        results = last_results
        people_count = len(results.boxes) if results.boxes is not None else 0

        people_mask, people_mask_source = detector.build_people_mask(results, frame.shape)
        usable_mask = align_mask_to_frame(usable_mask, frame.shape)
        people_mask = align_mask_to_frame(people_mask, frame.shape)

        if usable_mask.shape != people_mask.shape:
            raise RuntimeError(
                "Mask shape mismatch after resizing: "
                f"usable_mask={usable_mask.shape}, people_mask={people_mask.shape}, "
                f"frame={frame.shape}."
            )

        # Posture analysis
        boxes_xyxy = results.boxes.xyxy.cpu().numpy() if (results.boxes is not None and len(results.boxes) > 0) else []
        posture_summary = posture_classifier.analyze(boxes_xyxy, frame.shape)

        # Fusion analysis with dynamic USI and optical flow
        analysis = analyzer.analyze(
            usable_mask,
            people_mask,
            frame_bgr=frame,
            posture_summary=posture_summary,
        )

        level = analysis["level"]
        color = analysis["color"]

        annotated = results.plot()
        annotated = apply_free_space_overlay(
            annotated,
            analysis["free_mask"],
        )

        lines = (
            ("People Count", f"{people_count} (Eff: {posture_summary['weighted_count']})", (255, 255, 255)),
            ("Postures", f"Std:{posture_summary['standing_count']} Sit:{posture_summary['sitting_count']} Part:{posture_summary['partial_count']}", (220, 240, 255)),
            ("Usable Space Index (USI)", f"{analysis['usi']*100:.1f}% Free", (180, 255, 180)),
            ("Occupied Space", to_percent(analysis["occupied_ratio"]), (180, 220, 255)),
            ("Obstacle Space", to_percent(analysis["obstacle_ratio"]), (200, 200, 200)),
            ("Risk Level", f"{level} (Score: {analysis['risk_score']})", color),
            ("Motion Flow", f"Speed: {analysis['motion']['mean_speed']:.1f} px/f, Accel: {analysis['motion']['acceleration']:.1f}", (220, 220, 220)),
            ("Space Model", usable_mask_source, (200, 200, 200)),
            ("Alert", analysis["alert_msg"][:42], color),
        )

        draw_info_panel(annotated, lines, color)

        cv2.imshow(WINDOW_NAME, resize_for_display(annotated))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_index += 1



    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
