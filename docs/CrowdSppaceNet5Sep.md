# CrowdSpaceNet: Progress & Implementation Summary

This walkthrough summarizes the components implemented and validated during this session, aligned with the **Custom Model Research Roadmap**.

---

## 1. Accomplishments Overview

### A. Dataset Normalization & Manifest Preparation (Phase 2 & 3)

- **Unified Manifest**: Created and verified [dataset_manifest.csv](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/data/processed/dataset_manifest.csv) with **1,668 total entries**:
  - **Corridor**: 238 frames paired with real ground-truth floor masks (`data/raw/Corridor/ground_truth/frame_*_mask.png`).
  - **Mall**: 1,400 CCTV frames paired with YOLO bounding-box annotations (`data/raw/Mall/train/labels/*.txt`).
  - **Classroom**: 30 images mapped to counting ground truth (`labels.csv`).
- **Splits Assigned**: 70% Train, 20% Validation, 10% Test across all scenes.

---

### B. Usable-Space PyTorch Dataset Loader (Phase 6)

- Implemented [src/segmentation/dataset.py](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/segmentation/dataset.py):
  - Robust `SpaceSegmentationDataset` supporting RGBA/binary mask ingestion, ImageNet normalization, and augmentations (horizontal flips, brightness variation).
  - Clean `get_dataloaders()` helper yielding Train (168 samples), Val (47 samples), and Test (23 samples).

---

### C. Custom Usable-Space Segmenter V1 (`SpaceSegmenterNet`)

- Created [src/segmentation/space_segmenter_net.py](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/segmentation/space_segmenter_net.py):
  - **Lightweight Architecture**: Multi-scale inverted residual bottleneck blocks with U-Net style skip connections.
  - **Size**: **396,721 parameters** (ultra-lightweight, edge-ready, optimized for CPU inference).
  - Built-in OpenCV inference helper `predict_mask()` returning probability maps and binary masks.

---

### D. Model Training & Validation (Phase 6 & 10)

- Implemented [scripts/train_segmenter.py](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/train_segmenter.py) with Combined BCE + Soft Dice Loss and Cosine Annealing scheduler.
- **Trained on CPU for 10 epochs** on Corridor Ground Truth:
  - **Best Validation IoU**: **96.39%**
  - **Test Loss**: **0.1074**
  - **Test IoU**: **96.93%**
  - **Test Dice Score**: **98.44%**
  - **Test Pixel Accuracy**: **98.38%**
  - Model weights saved to: [models/usable_space_v1.pt](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/models/usable_space_v1.pt)

---

### E. Posture-Aware Crowd Weighting (Phase 7)

- Implemented [src/detection/posture_classifier.py](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/detection/posture_classifier.py):
  - Aspect ratio and boundary truncation classification into `standing` ($w=1.0$), `sitting` ($w=0.4$), and `partial` ($w=0.6$).
  - Outputs effective weighted count:
    $$\text{effective\_count} = 1.0 \times N_{\text{standing}} + 0.4 \times N_{\text{sitting}} + 0.6 \times N_{\text{partial}}$$

---

### F. Novel Dynamic Usable Space Index (USI) & Flow Risk Module (Phase 8)

- Updated [src/fusion/crowd_analyzer.py](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/fusion/crowd_analyzer.py):
  - **Dynamic USI**:
    $$\text{USI} = \frac{\text{Free Walkable Space}}{\text{Total Walkable Space}}$$
  - **Risk Categorization**: Safe ($\ge 0.75$), Moderate ($0.50-0.75$), High Risk ($0.28-0.50$), Critical ($< 0.28$).
  - **Farneback Optical Flow**: Measures velocity, acceleration surges, and turbulence in usable walkable zones.
  - **Composite Risk Score (CRI)**: Fuses space depletion with crowd motion surges.

---

### G. Evaluation Suite (Phase 11)

- Implemented [evaluation/evaluate_space_models.py](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/evaluation/evaluate_space_models.py) to benchmark IoU, Dice, latency, and FPS.

---

## 2. Next Steps for Tomorrow

1. Run the benchmark script [evaluation/evaluate_space_models.py](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/evaluation/evaluate_space_models.py) to generate the comparison table against the SegFormer baseline.
2. Integrate the trained custom segmenter model into [scripts/run_video.py](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/run_video.py) for real-time video demo with live USI and posture breakdown overlay.
3. Train/fine-tune Custom Detector V1 on the 1,400 Mall dataset frames (`scripts/train_detector.py`).

5th September 12 50 PM latest update
Here is an exact, phase-by-phase status audit showing **what has been completed**, **what is currently working**, and **where we are right now on your roadmap**:

---

# 🗺️ Roadmap Progress & Status Audit

| Phase        | Description                   |       Status        | Evidence / Implemented Components                                                                                                                                                                                                                                                                                                                         |
| :----------- | :---------------------------- | :-----------------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Phase 1**  | **Baseline Prototype**        | **100% Completed**  | YOLO detection + manual/SegFormer space mask baseline tested on video files (`crowd3.mp4`).                                                                                                                                                                                                                                                               |
| **Phase 2**  | **Dataset Collection**        | **100% Completed**  | **2,268 total frames** organized across 3 diverse scenes:<br>• **Mall**: 2,000 CCTV frames with bounding boxes<br>• **Corridor**: 238 frames with pixel-level ground truth masks<br>• **Classroom**: 30 frames with headcount labels                                                                                                                      |
| **Phase 3**  | **Annotation & Manifest**     |  **95% Completed**  | Generated [`dataset_manifest.csv`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/data/processed/dataset_manifest.csv) pairing 2,268 images with official `train`, `valid`, and `test` splits and label files.                                                                            |
| **Phase 4**  | **Occlusion & Dense Crowds**  | **40% In Progress** | Posture & boundary-truncation logic implemented in [`posture_classifier.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/detection/posture_classifier.py). Dedicated partial-body/head model training is next.                                                                     |
| **Phase 5**  | **Multi-Scale Handling**      | **60% In Progress** | Multi-scale inverted residual pyramid (4 resolution stages + skip connections) built into our custom segmentation network.                                                                                                                                                                                                                                |
| **Phase 6**  | **Usable-Space Segmentation** |  **95% Completed**  | Built **`SpaceSegmenterNet`** (396k params). Trained on Corridor real masks ([`models/usable_space_v1.pt`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/models/usable_space_v1.pt)).<br>**Test Results**: **97.05% IoU**, **98.49% Dice**, **98.38% Pixel Acc**. Replaced manual masks. |
| **Phase 7**  | **Posture Awareness**         |  **90% Completed**  | Implemented [`posture_classifier.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/detection/posture_classifier.py). Computes effective weighted count: `1.0*standing + 0.4*sitting + 0.6*partial`. Displayed live on video.                                                        |
| **Phase 8**  | **Motion & Early Risk**       |  **90% Completed**  | Implemented `MotionAnalyzer` in [`crowd_analyzer.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/fusion/crowd_analyzer.py) (Farneback dense optical flow). Calculates speed, surge acceleration, and composite risk score.                                                        |
| **Phase 9**  | **Environmental Robustness**  | **40% In Progress** | Data augmentations (brightness variation, horizontal flips, normalization) built into [`dataset.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/segmentation/dataset.py).                                                                                                         |
| **Phase 10** | **Training Strategy**         | **50% In Progress** | Custom Space Segmenter V1: **Trained & Saved**.<br>Motion Risk & Fusion: **Built & Working**.<br>**Next Target**: Train **Custom Detector V1** on Mall dataset.                                                                                                                                                                                           |
| **Phase 11** | **Evaluation & Benchmarks**   | **50% In Progress** | **Space Segmentation Benchmark Completed**: Tested SegFormer vs. Custom V1 on held-out test set ([`space_segmentation_benchmark.json`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/evaluation/results/space_segmentation_benchmark.json)).<br>Detector benchmark pending.              |
| **Phase 12** | **Real-Time Optimization**    |  **85% Completed**  | Custom model is ultra-lightweight (396k params), running at **19.3 FPS on pure CPU** (15× faster than SegFormer's 1.3 FPS). Frame-skipping supported.                                                                                                                                                                                                     |
| **Phase 13** | **CCTV Integration**          |  **85% Completed**  | [`scripts/run_video.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/run_video.py) has a live CCTV dashboard showing: Count + Posture breakdown, Dynamic USI % free space, Flow Speed, Risk Level, and Explainable Alert.                                                      |

---

# 💡 Where We Stand on the Core Novelties

Your roadmap outlined 4 novel contributions:

1. **Dynamic Usable Space Index (USI)**:
   $$\text{USI} = \frac{\text{Free Walkable Space}}{\text{Total Walkable Space}}$$
   **Status: Implemented & Working live.**
2. **Posture-Aware Crowd Weighting**:
   $$\text{Effective Count} = 1.0 \times \text{Stand} + 0.4 \times \text{Sit} + 0.6 \times \text{Partial}$$
   **Status: Implemented & Working live.**
3. **Motion-Flow Based Early Risk Scoring**:
   Combines space depletion with optical flow speed surges in walkable zones.
   **Status: Implemented & Working live.**
4. **Real-Time Edge-Friendly Model**:
   `SpaceSegmenterNet` (396k parameters, **19.3 FPS** on CPU vs. 1.3 FPS SegFormer).
   **Status: Trained, Evaluated, and Verified.**

---

# 🎯 Where We Are Right Now (Immediate Next Step)

According to your roadmap:

```text
First training target:
Custom Detector V1
```

We already have:

- The 2,000 Mall CCTV annotated images ready in `data/raw/Mall/` across `train`, `valid`, and `test`.
- The baseline YOLO26 model working.

**Our exact next move:**
Train / Fine-tune **Custom Detector V1** on the 2,000 Mall CCTV frames, then benchmark it against the off-the-shelf YOLO baseline on:

- **Counting MAE** (Mean Absolute Error)
- **Counting RMSE**
- **mAP@50**
- **Detection Precision & Recall in dense CCTV angles**
