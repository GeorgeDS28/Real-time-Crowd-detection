"""
Test script for simple people counting with YOLO26.
"""

import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import cv2
from src.detection.person_detector import PersonDetector
from src.fusion.crowd_analyzer import CrowdAnalyzer

# Load a single frame
video_path = 'data/samples/crowd4.mp4'

cap = cv2.VideoCapture(video_path)
ok, frame = cap.read()
cap.release()

if not ok:
    print('Failed to read frame')
    exit(1)

# Detect people with YOLO26 (your fine-tuned model)
detector = PersonDetector(model_path='models/mall_detector_v1.pt', confidence=0.25, imgsz=512)
results = detector.detect(frame)
yolo_count = len(results.boxes) if results.boxes is not None else 0

print(f'YOLO26 (mall_detector_v1.pt) detected: {yolo_count} people')

# Analyze with crowd analyzer
analyzer = CrowdAnalyzer()
analysis = analyzer.analyze(yolo_count=yolo_count)

print()
print('=== Final Result ===')
print(f'People Count: {analysis["people_count"]}')
print(f'Method: {analysis["method"]}')
