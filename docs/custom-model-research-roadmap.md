Here is your complete, **strictly sequential, phase-by-phase roadmap**. 

Every phase has:
1. A single **Final Aim**.
2. Concrete **Step-by-step actions**.
3. Clear **Completion Criteria** (how we know it is 100% finished).
4. **Strict Execution Rule**: We finish each phase **100% to completion** before touching the next phase. No overlapping or partial progress.

---

# 📋 CrowdSpaceNet: Sequential Master Roadmap

```text
[Phase 1: Datasets] ➔ [Phase 2: Space Segmenter] ➔ [Phase 3: Custom Detector]
        ↓
[Phase 4: Posture]  ➔ [Phase 5: Motion Flow]     ➔ [Phase 6: Fusion & USI]
        ↓
[Phase 7: CCTV Dashboard] ➔ [Phase 8: Evaluation & Final Report]
```

---

## Phase 1: Dataset Consolidation & Ground-Truth Preparation
* **Final Aim**: Establish a 100% verified, unified indoor dataset manifest pairing all images with their ground-truth labels and verified splits.
* **Steps**:
  * **Step 1.1**: Index the 2,000 Mall CCTV frames across their official `train` (1,400), `valid` (200), and `test` (400) folders with matching YOLO bounding-box `.txt` files.
  * **Step 1.2**: Index the 238 Corridor frames and pair each with its ground-truth floor mask (`frame_*_mask.png`).
  * **Step 1.3**: Index the 30 Classroom frames and pair with head-count ground truth (`labels.csv`).
  * **Step 1.4**: Run [`scripts/prepare_dataset.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/prepare_dataset.py) to generate the unified [`data/processed/dataset_manifest.csv`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/data/processed/dataset_manifest.csv).
  * **Step 1.5**: Verify data integrity (confirm zero missing labels, zero broken image paths).
* **Completion Criteria**: Manifest contains exactly 2,268 verified, paired rows with zero broken paths.
* **Current Status**: **100% COMPLETED** ✅

---

## Phase 2: Usable-Space Segmentation (Space Branch)
* **Final Aim**: Build, train, and thoroughly benchmark an edge-ready custom usable-space segmentation model (`SpaceSegmenterNet`) that replaces manual masks and outperforms the SegFormer baseline on CPU.
* **Steps**:
  * **Step 2.1**: Implement the PyTorch dataset loader with data augmentations ([`src/segmentation/dataset.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/segmentation/dataset.py)).
  * **Step 2.2**: Design and build the lightweight `SpaceSegmenterNet` architecture (396k parameters, inverted residual blocks + skip connections in [`src/segmentation/space_segmenter_net.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/segmentation/space_segmenter_net.py)).
  * **Step 2.3**: Build training script with Combined BCE + Soft Dice Loss and Cosine Annealing scheduler ([`scripts/train_segmenter.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/train_segmenter.py)).
  * **Step 2.4**: Train for 10 epochs on ground truth and save checkpoint weights to [`models/usable_space_v1.pt`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/models/usable_space_v1.pt).
  * **Step 2.5**: Run automated benchmark ([`evaluation/evaluate_space_models.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/evaluation/evaluate_space_models.py)) comparing `SpaceSegmenterNet V1` vs. `SegFormer-B0 Baseline` on the held-out test set.
* **Completion Criteria**: Custom model trained and verified with >95% IoU and >15 FPS on CPU.
* **Current Status**: **100% COMPLETED** ✅ (Achieved **97.05% IoU**, **98.49% Dice**, **19.3 FPS** vs. SegFormer's 1.3 FPS).

---

## Phase 3: Custom Person & Crowd Detection (People Branch)
* **Final Aim**: Train and evaluate a custom CCTV-specialized crowd detector (`Custom Detector V1`) on our 2,000 Mall frames, proving superior counting and detection accuracy over generic off-the-shelf YOLO.
* **Steps**:
  * **Step 3.1**: Create YOLO dataset configuration file (`configs/mall_crowd.yaml`) referencing Mall `train`, `valid`, and `test` image paths.
  * **Step 3.2**: Benchmark the off-the-shelf baseline (`yolo26n.pt`) on the 400 held-out test images to record baseline metrics:
    * Mean Absolute Error (MAE) for crowd counting
    * Root Mean Square Error (RMSE)
    * mAP@50 and mAP@50-95
  * **Step 3.3**: Implement the custom detector training script ([`scripts/train_detector.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/train_detector.py)) with fine-tuning parameters and early stopping.
  * **Step 3.4**: Train / fine-tune the detector on the 1,400 Mall CCTV training images using `yolo26n` as the initial backbone.
  * **Step 3.5**: Save best weights to `models/crowd_detector_v1.pt` and re-evaluate on the 400 test images.
  * **Step 3.6**: Generate comparative benchmark table: **Generic YOLO26 Baseline vs. Custom Detector V1**.
* **Completion Criteria**: Custom model weights saved, and benchmark table shows measurable reduction in counting MAE/RMSE and higher CCTV detection precision.
* **Current Status**: ⏳ **NEXT IN QUEUE (Ready to start now)**

---

## Phase 4: Posture Awareness & Occlusion Weighting
* **Final Aim**: Classify detected individuals into posture categories (`standing`, `sitting`, `partial/occluded`) and compute posture-weighted effective crowd congestion.
* **Steps**:
  * **Step 4.1**: Finalize aspect-ratio and edge-truncation classification rules in [`src/detection/posture_classifier.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/detection/posture_classifier.py).
  * **Step 4.2**: Verify mathematical weighting formulation:
    $$\text{Effective Count} = 1.0 \times N_{\text{standing}} + 0.4 \times N_{\text{sitting}} + 0.6 \times N_{\text{partial}}$$
  * **Step 4.3**: Create standalone validation test evaluating posture accuracy on Classroom images (seated students) vs. Mall frames (standing shoppers).
  * **Step 4.4**: Document posture classification accuracy and confusion matrix.
* **Completion Criteria**: Posture classification validated with test script outputting accurate breakdowns across seated and standing test scenes.
* **Current Status**: ⏳ **Pending Phase 3 completion**

---

## Phase 5: Motion Dynamics & Optical Flow Risk Analysis
* **Final Aim**: Implement ultra-lightweight optical flow analysis strictly within usable walkable zones to detect crowd velocity, sudden rushes, and directional turbulence.
* **Steps**:
  * **Step 5.1**: Implement Farneback dense optical flow engine in [`src/fusion/crowd_analyzer.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/fusion/crowd_analyzer.py).
  * **Step 5.2**: Apply spatial masking so optical flow is computed **only on walkable floor pixels** (ignoring moving background objects, walls, or ceiling fans).
  * **Step 5.3**: Compute motion dynamics:
    * Mean velocity magnitude ($\bar{v}$)
    * Peak velocity ($v_{95}$)
    * Sudden acceleration surge ($\Delta v$)
    * Directional turbulence (angular standard deviation)
  * **Step 5.4**: Measure and optimize runtime latency to guarantee motion analysis runs in $< 8\text{ ms}$ on CPU.
* **Completion Criteria**: Optical flow outputs stable velocity and acceleration metrics on sample video streams without dropping pipeline frame rate.
* **Current Status**: ⏳ **Pending Phase 4 completion**

---

## Phase 6: Space-Crowd Fusion & Novel Dynamic USI
* **Final Aim**: Formulate, implement, and mathematically validate the novel **Dynamic Usable Space Index (USI)** and Composite Risk Score combining all three branches.
* **Steps**:
  * **Step 6.1**: Implement the formal Dynamic Usable Space Index:
    $$\text{USI} = \frac{\text{Free Usable Walkable Area}}{\text{Total Usable Floor Area}}$$
  * **Step 6.2**: Establish standardized risk state thresholds:
    * $\text{USI} \ge 0.75 \rightarrow \mathbf{SAFE}$
    * $0.50 \le \text{USI} < 0.75 \rightarrow \mathbf{MODERATE}$
    * $0.28 \le \text{USI} < 0.50 \rightarrow \mathbf{HIGH\ DENSITY}$
    * $\text{USI} < 0.28 \rightarrow \mathbf{CRITICAL\ (STAMPEDE\ RISK)}$
  * **Step 6.3**: Implement Composite Risk Index (CRI) fusing space depletion ($1-\text{USI}$) with motion surge factor ($\Delta v$).
  * **Step 6.4**: Implement dynamic explainable alert generation (e.g., *"Warning: Walkable area restricted to 31% with elevated movement surge"*).
  * **Step 6.5**: Create a unit test validating all risk states across empty, normal, dense, and bottleneck scenarios.
* **Completion Criteria**: Automated test passes verifying all 4 risk tiers and alert strings match expected physical crowd scenarios.
* **Current Status**: ⏳ **Pending Phase 5 completion**

---

## Phase 7: Real-Time CCTV Pipeline & Live Dashboard
* **Final Aim**: Deliver an end-to-end operational CCTV software application (`run_video.py`) running live with an interactive dashboard overlay.
* **Steps**:
  * **Step 7.1**: Integrate all models (Custom Detector V1, SpaceSegmenterNet V1, Posture Classifier, Motion Analyzer, and Fusion Module) into [`scripts/run_video.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/run_video.py).
  * **Step 7.2**: Finalize visual HUD overlay:
    * Semi-transparent green highlight on free walkable floor
    * Bounding boxes color-coded by posture (Green = Standing, Blue = Sitting, Orange = Partial)
    * Heads-up info panel displaying People Count, Posture Count, USI %, Flow Speed, and Risk Alert banner
  * **Step 7.3**: Support all input sources:
    * Pre-recorded video files (`--video path/to/video.mp4`)
    * Live webcam (`--video 0`)
    * CCTV RTSP IP stream (`--video rtsp://...`)
  * **Step 7.4**: Verify smooth real-time execution (>15 FPS) on laptop CPU.
* **Completion Criteria**: The system launches with a single terminal command on any video/camera source and displays the complete real-time dashboard smoothly.
* **Current Status**: ⏳ **Pending Phase 6 completion**

---

## Phase 8: Scientific Evaluation, Ablation Study & Final Report
* **Final Aim**: Conduct comprehensive comparative evaluation and compile all tables, charts, and text required for your IPD project report or research publication.
* **Steps**:
  * **Step 8.1**: Compile Master Detection Table (Off-the-shelf YOLO vs. Custom Detector V1: Precision, Recall, mAP@50, Counting MAE, Counting RMSE).
  * **Step 8.2**: Compile Master Space Segmentation Table (SegFormer Baseline vs. SpaceSegmenterNet V1: IoU, Dice, Accuracy, Latency, FPS).
  * **Step 8.3**: Perform Ablation Study proving each novel contribution's value:
    * *Model A*: Standard YOLO count only
    * *Model B*: Standard YOLO + Usable Space (USI)
    * *Model C*: Posture-Aware Count + USI
    * *Model D (Full CrowdSpaceNet)*: Posture + USI + Motion Flow Surge
  * **Step 8.4**: Save visual figures (overlay screenshots, qualitative comparisons, confusion matrices).
  * **Step 8.5**: Assemble the final project report draft highlighting novelties and real-world applicability.
* **Completion Criteria**: Complete, publication-grade evaluation tables and written documentation ready for submission.
* **Current Status**: ⏳ **Pending Phase 7 completion**

---

### Our Current Position:
* **Phase 1**: **100% DONE** (2,268 frames consolidated).
* **Phase 2**: **100% DONE** (`SpaceSegmenterNet` trained, 97.05% IoU, 19.3 FPS).
* **Current Action**: We start **Phase 3 (Step 3.1 & 3.2)**: Set up `configs/mall_crowd.yaml` and evaluate the baseline detector on the 400 Mall test frames.

Whenever you are ready, say the word and we will begin **Phase 3, Step 3.1**!
