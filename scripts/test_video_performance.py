"""
Test video processing performance without GUI.
"""

import sys
from pathlib import Path
import time

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import cv2
from src.detection.person_detector import PersonDetector
from src.fusion.crowd_analyzer import CrowdAnalyzer

video_path = 'data/samples/crowd4.mp4'

# Initialize detector
detector = PersonDetector(model_path='models/mall_detector_v1.pt', confidence=0.25, imgsz=512)
analyzer = CrowdAnalyzer()

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print('Failed to open video')
    exit(1)

print(f'Processing {video_path}...')
print('Frame | People Count | Time (ms)')
print('-' * 40)

frame_count = 0
total_time = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    if frame_count >= 20:  # Process first 20 frames
        break

    start_time = time.time()
    results = detector.detect(frame)
    yolo_count = len(results.boxes) if results.boxes is not None else 0
    analysis = analyzer.analyze(yolo_count=yolo_count)
    elapsed = (time.time() - start_time) * 1000

    total_time += elapsed
    print(f'{frame_count:5d} | {analysis["people_count"]:12d} | {elapsed:8.1f}')

    frame_count += 1

cap.release()

print('-' * 40)
print(f'Average inference time: {total_time/frame_count:.1f} ms')
print(f'Estimated FPS: {1000/(total_time/frame_count):.1f}')
