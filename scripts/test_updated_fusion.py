"""
Test script for the updated Fusion Layer-2 with Stampede Risk Score.
"""

import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import cv2
import numpy as np
from src.detection.person_detector import PersonDetector
from src.fusion.crowd_analyzer import CrowdAnalyzer
from src.density.csrnet_estimator import DensityEstimator

# Load a single frame
video_path = 'data/samples/crowd4.mp4'
mask_path = 'data/samples/crowd4_usable_mask.png'
area_sqm = 50.0  # Small area to test high density scenario

cap = cv2.VideoCapture(video_path)
ok, frame = cap.read()
cap.release()

if not ok:
    print('Failed to read frame')
    exit(1)

# Detect people
detector = PersonDetector(model_path='models/mall_detector_v1.pt', confidence=0.20, imgsz=640)
results = detector.detect(frame)
people_count = len(results.boxes) if results.boxes is not None else 0

# Build masks
people_mask, _ = detector.build_people_mask(results, frame.shape)
usable_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127

# Initialize analyzer
analyzer = CrowdAnalyzer(
    safe_density=1.0,
    critical_density=4.0,
    safe_capacity=None,
    critical_growth_rate=20,
    fps=30.0
)

# Density estimation
density_estimator = DensityEstimator()
if results.boxes is not None:
    boxes = results.boxes.xyxy.cpu().numpy()
    density_estimate = density_estimator.estimate_from_boxes(boxes, frame.shape)
else:
    density_estimate = None

# Analyze
monitored_area_sqm = area_sqm
walkable_area_sqm = monitored_area_sqm * float(np.mean(usable_mask))

# Simulate growth by adding multiple frames
print('\nSimulating growth over time...')
for i in range(5):
    analysis = analyzer.analyze(
        usable_mask=usable_mask,
        people_mask=people_mask,
        people_count=people_count + i * 10,  # Simulate rapid growth
        monitored_area_sqm=monitored_area_sqm,
        walkable_area_sqm=walkable_area_sqm,
        density_estimate=density_estimate,
    )
    print(f'Frame {i+1}: Count={people_count + i * 10}, Growth Rate={analysis["influx_growth_rate"]:+.1f}, Risk Score={analysis["stampede_risk_score"]:.1f}')

# Reset tracking for final analysis
analyzer.reset_tracking()

# Final analysis with actual count
analysis = analyzer.analyze(
    usable_mask=usable_mask,
    people_mask=people_mask,
    people_count=people_count,
    monitored_area_sqm=monitored_area_sqm,
    walkable_area_sqm=walkable_area_sqm,
    density_estimate=density_estimate,
)

print(f'=== Updated Fusion Layer-2 Test ({Path(video_path).name}) ===')
print(f'People Count: {analysis["people_count"]}')
print(f'Crowd Density: {analysis["crowd_density"]:.2f} persons/m²')
print(f'Usable Space: {analysis["usable_space_pct"]:.1f}%')
print(f'Remaining Capacity: {analysis["remaining_capacity"]} people')
print(f'Influx Growth Rate: {analysis["influx_growth_rate"]:+.1f} people/min')
print(f'Count Confidence: {analysis["count_confidence"]:.1f}%')
print(f'Stampede Risk Score: {analysis["stampede_risk_score"]:.1f} / 100')
print(f'Risk Level: {analysis["risk_level"]}')
print()
print('Risk Components:')
print(f'  Density Risk: {analysis["risk_components"]["density_risk"]:.3f}')
print(f'  Capacity Risk: {analysis["risk_components"]["capacity_risk"]:.3f}')
print(f'  Growth Risk: {analysis["risk_components"]["growth_risk"]:.3f}')
print(f'  Available Space Risk: {analysis["risk_components"]["available_space_risk"]:.3f}')
print(f'  Uncertainty Penalty: {analysis["risk_components"]["uncertainty_penalty"]:.3f}')
