# 📄 Documentation (Create this)

## Phase 3 – Step 3.1: Modular Refactoring

### Objective

Refactor the crowd analysis system into modular components while preserving existing functionality.

### Modules Created

#### 1. `src/detection/person_detector.py`

**Responsibilities**

- Load the YOLO model.
- Perform person detection.
- Generate person masks using segmentation or bounding boxes.

#### 2. `src/fusion/crowd_analyzer.py`

**Responsibilities**

- Compute occupied usable area.
- Compute free usable area.
- Compute obstacle area.
- Calculate occupancy ratios.

### Changes in `run_video.py`

- Removed direct YOLO model usage.
- Delegated detection to `PersonDetector`.
- Delegated crowd calculations to `CrowdAnalyzer`.
- Kept visualization logic in `run_video.py`.

### Outcome

The project functionality remained unchanged while achieving improved modularity, maintainability, and extensibility.

### Status

✅ Successful

---

# 🚨 One Important Cleanup Before We Continue

Since you've confirmed everything works, **now it's safe to remove duplicate code**.

Delete these three functions from `run_video.py`:

```python
build_people_mask_from_boxes()

build_people_mask_from_segments()

build_people_mask()
```

Why?

Because the exact same responsibility now lives inside:

```text
src/detection/person_detector.py
```

This follows our rule:

> **Move → Test → Delete**

Never delete before testing.

Also remove this import from `run_video.py`:

```python
from ultralytics import YOLO
```

because it's no longer used there.

---

# 🚀 Next Phase (The Exciting Part)

Now the architecture is ready.

We'll stop refactoring and start adding **new AI capabilities**.

The next module is:

```text
src/
    segmentation/
        usable_space_segmentor.py
```

This is where your project becomes a **research project** instead of just a YOLO application.

The new pipeline will be:

```text
Frame
   │
   ▼
Semantic Segmentation
   │
   ▼
AI-generated Usable Mask
   │
   ▼
Person Detector
   │
   ▼
Crowd Analyzer
   │
   ▼
Display
```
