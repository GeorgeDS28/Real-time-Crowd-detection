# Team Task Allocation

## Goal

Use the team effectively while the technical lead focuses on model design, training, and real-time implementation.

Team size:

```text
4 members
```

Technical lead:

```text
George
```

## Member 1: Technical Lead

Main responsibility:

```text
Model and system development
```

Tasks:

- Maintain current baseline pipeline
- Design Custom Detector V1
- Prepare training scripts
- Train/fine-tune models
- Implement usable-space segmentation
- Add motion/flow risk logic
- Run evaluation
- Optimize speed
- Prepare final CCTV demo

Immediate task:

```text
Create training-ready dataset format and first custom detector config.
```

## Member 2: Dataset Collection Lead

Main responsibility:

```text
Collect diverse data for training and testing.
```

Collect:

- Classroom scenes
- Corridor scenes
- Shop/mall scenes
- Sparse crowd scenes
- Dense crowd scenes
- Sitting people scenes
- Standing people scenes
- Partial/occluded people scenes
- Low-light scenes
- Blurry/motion scenes
- Outdoor/weather scenes if possible

Maintain a dataset sheet with:

- File name
- Scene type
- Source
- Lighting
- Camera angle
- Approximate count
- Crowd condition
- Notes

Immediate task:

```text
Collect 100-200 images or short video clips and organize them by scene type.
```

## Member 3: Annotation Lead

Main responsibility:

```text
Prepare labels for training.
```

Annotation labels:

```text
person_standing
person_sitting
person_partial
head
shoulder_upper_torso
usable_space
obstacle_space
bottleneck_region
```

Rules:

- Label partly visible people if head/torso is visible.
- Use `person_partial` when full body is not visible.
- Use `person_sitting` when posture is clearly seated.
- Use `person_standing` for standing/walking people.
- Mark walkable area as `usable_space`.
- Mark shelves, desks, walls, counters, furniture, and blocked regions as `obstacle_space`.

Immediate task:

```text
Annotate 30 sample images first, then review quality before scaling up.
```

## Member 4: Research, Documentation, and Evaluation Lead

Main responsibility:

```text
Maintain research evidence and experiment records.
```

Tasks:

- Collect related papers
- Maintain literature review notes
- Track baseline model results
- Track custom model results
- Prepare comparison tables
- Prepare graphs
- Collect screenshots of outputs
- Help write final report

Metrics to track:

- Precision
- Recall
- F1-score
- mAP
- Counting MAE
- Segmentation IoU
- FPS
- Latency
- Crowd-level accuracy

Immediate task:

```text
Create literature summary and experiment tracking table.
```

## Weekly Workflow

Every week:

1. Dataset member adds new data.
2. Annotation member labels selected data.
3. Technical lead trains/tests model.
4. Documentation member records results.
5. Team reviews failures and decides what data is missing.

## First 7-Day Plan

Day 1:

```text
Finalize labels and dataset folder structure.
```

Day 2-3:

```text
Collect and sort initial dataset.
```

Day 3-5:

```text
Annotate first 30-50 images.
```

Day 5-6:

```text
Train or fine-tune Custom Detector V1.
```

Day 7:

```text
Compare baseline vs Custom Detector V1 and document results.
```
