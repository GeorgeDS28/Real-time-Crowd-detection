# 📄 Documentation

---

# ✅ Phase 3 — Step 3.1 (Part 1) Completed

We have successfully extracted the **Person Detection Module**.

Before:

```text
run_video.py

↓
300+ lines doing everything
```

Now:

```text
run_video.py

↓

PersonDetector

↓

YOLO

↓

Results
```

This is your first step toward a **modular architecture**.

---

# Why this is important

Suppose tomorrow you decide to replace

```
YOLO11
```

with

```
RT-DETR
```

or

```
YOLOv12
```

or

```
Grounding DINO
```

You **won't touch** the rest of the project.

Only this file changes:

```text
src/
    detection/
        person_detector.py
```

Everything else remains exactly the same.

This is called **low coupling**, and it's one of the key principles of good software architecture.

---

# Current Architecture

```text
run_video.py
       │
       ▼
PersonDetector
       │
       ▼
YOLO Model
       │
       ▼
Detection Results
```

Next, we'll do something similar for the crowd analysis.

---

## Phase 3 – Step 3.1 (Part 1): Person Detection Module Refactoring

### Objective

Refactor the monolithic `run_video.py` by extracting all person detection functionality into a dedicated module.

### Changes Made

- Created `src/detection/person_detector.py`
- Implemented a `PersonDetector` class.
- Moved YOLO model initialization into the class.
- Moved person detection logic into the `detect()` method.
- Moved people mask generation into the `build_people_mask()` method.
- Updated `run_video.py` to use the new module.

### Result

The application's functionality remained unchanged, while improving modularity and maintainability.

### Benefits

- Separation of concerns.
- Easier future replacement of the detection model.
- Cleaner project architecture.
- Improved code reusability.
- Better alignment with research-grade software development practices.

---
