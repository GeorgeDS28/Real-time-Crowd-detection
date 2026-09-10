# Phase 2: Usable Space Segmentation

## Goal

Improve the MVP so the system understands usable space more intelligently.

The final Phase 2 goal is:

```text
usable_space = floor_region - obstacle_region - person_region
```

This means the system should not treat every visible floor pixel as usable. Floor under desks, chairs, furniture, platforms, and people should be removed from usable space.

## Current Phase 2A Step

Instead of immediately starting heavy segmentation training, we first added a practical improvement:

```text
free_usable_space = manual_usable_mask - detected_people_area
```

This keeps the manually created usable-space mask from Phase 1, but now removes the area occupied by detected people.

## Why This Step Matters

In Phase 1, the system used:

```text
crowd_score = people_count / usable_ratio
```

The usable ratio stayed fixed because it came only from `usable_mask.png`.

In Phase 2A, the system now estimates:

- Total usable space
- Usable space occupied by detected people
- Free usable space remaining

The crowd score now uses free usable space:

```text
crowd_score = people_count / free_usable_ratio
```

This is closer to the research idea because crowding depends not only on how many people exist, but how much walkable space remains available.

## Code Updated

Updated file:

```text
scripts/run_video.py
```

Added:

```python
def build_people_mask(results, frame_shape):
```

This function creates a binary mask from YOLO person bounding boxes.

Then the pipeline calculates:

```text
occupied_usable_mask = resized_mask & people_mask
free_usable_mask = resized_mask & ~people_mask
```

## Display Output

The video overlay now shows:

```text
People: N | Usable: X | Free: Y | Occupied: Z | Crowd: LEVEL
```

Meaning:

- `People`: number of detected people
- `Usable`: total usable-space ratio from the manual mask
- `Free`: frame ratio still usable after removing detected people
- `Occupied`: percentage of usable mask currently covered by people boxes
- `Crowd`: LOW, MEDIUM, or HIGH

## Important Limitation

The current people area is based on YOLO bounding boxes, not exact person segmentation.

Bounding boxes include extra background around each person, so occupied space may be slightly overestimated.

This is acceptable for Phase 2A because it is simple and works with the current YOLO detection model.

## Next Phase 2B Step

Replace bounding-box person areas with actual segmentation masks.

Possible approach:

```text
Use YOLO segmentation model, such as yolo26n-seg.pt, to get person masks.
```

This would make:

```text
person_region
```

more accurate than bounding boxes.

## Phase 2B Step Completed: Person Segmentation Masks

Updated:

```text
scripts/run_video.py
```

The pipeline now uses:

```text
yolo26n-seg.pt
```

instead of:

```text
yolo26n.pt
```

This allows YOLO to return person-shaped segmentation masks.

### What Changed

Before Phase 2B:

```text
person_region = YOLO bounding boxes
```

Now:

```text
person_region = YOLO segmentation masks
```

If segmentation masks are available, the code subtracts the actual detected person shapes from usable space.

If masks are not available, the code falls back to bounding boxes.

### New Display Field

The video overlay now includes:

```text
Mask: segments
```

or:

```text
Mask: boxes
```

Meaning:

- `segments`: person-shaped segmentation masks are being used
- `boxes`: fallback bounding boxes are being used

### Issue to Watch For

On the first run, Ultralytics may need to download:

```text
yolo26n-seg.pt
```

If the download fails because of internet access, manually download the model or temporarily switch `MODEL_NAME` in `scripts/run_video.py` back to:

```text
yolo26n.pt
```

### Result

This improves the free-space estimate because the system no longer subtracts the entire rectangle around each person when segmentation masks are available.

## Later Phase 2C Step

Replace the manual usable-space mask with a semantic segmentation model.

The model should classify:

```text
usable: floor, walkway, open path
non_usable: wall, desk, chair, table, platform, pillar, board, furniture
dynamic_people: detected people area
```

Possible future models:

- Mask2Former
- MMSegmentation models
- Fine-tuned semantic segmentation model on classroom/corridor images

## Phase 2 Status

Phase 2 has started.

Current completed improvement:

```text
manual usable space - detected people segmentation masks
```

## Phase 2C Step Completed: Improved Space Metrics and Display

The output was improved because the previous display could show `Crowd: HIGH` even when the scene did not look highly crowded.

### Problem Faced

The earlier crowd score used:

```text
crowd_score = people_count / free_usable_ratio
```

This was too sensitive.

Example:

```text
People: 22
Free: 0.19
```

can produce a very large score even if the people are spread out.

Another issue was that `crowd2.mp4` was still using the old classroom mask:

```text
data/samples/usable_mask.png
```

That mask belonged to a different classroom camera angle, so it made usable space inaccurate.

### Fix

The pipeline now uses a per-video mask path:

```text
data/samples/crowd2_usable_mask.png
```

If this mask does not exist, the program uses the full frame as usable space for that run.

This is better for `crowd2.mp4` because the video appears to be an open overhead floor scene.

### New Visual Output

The program now draws a light green overlay on free usable space:

```text
free_usable_space = usable_space - person_region
```

The green area means:

```text
space currently available and not occupied by detected people
```

### New Display Fields

The display panel now shows:

```text
Count
Total space
Obstacle space
Person occupied
Free space
Crowd
Masks
```

Meaning:

- `Count`: number of people detected by YOLO
- `Total space`: full frame area, shown as 100% unless square-metre calibration is added
- `Obstacle space`: black/non-usable part of the usable-space mask
- `Person occupied`: usable-space area currently occupied by detected people
- `Free space`: usable-space area currently available
- `Crowd`: VERY LOW, LOW, MEDIUM, HIGH, or VERY HIGH
- `Masks`: shows whether space came from a manual mask or full frame, and whether people came from segments or boxes

### New Crowd Levels

The crowd level now supports:

```text
VERY LOW
LOW
MEDIUM
HIGH
VERY HIGH
```

It now mainly uses:

```text
occupied usable-space ratio
```

This is more stable than using raw people count alone.

The current thresholds are:

```text
VERY LOW  = occupied usable space < 6%
LOW       = 6% to 14%
MEDIUM    = 14% to 24%
HIGH      = 24% to 35%
VERY HIGH = 35% or more
```

This fixed the issue where a frame with around `8.6%` person occupied space was incorrectly shown as `HIGH`.

### Better Partial-Person Detection

The YOLO confidence threshold was lowered:

```text
CONFIDENCE_THRESHOLD = 0.20
```

The inference image size was first increased:

```text
INFERENCE_IMAGE_SIZE = 1280
```

This can help detect smaller or partly visible people, but it may also create more false positives.

### Speed Improvement

The video became slow because YOLO segmentation at high resolution is expensive.

To improve speed, the inference size was reduced:

```text
INFERENCE_IMAGE_SIZE = 960
```

The script also processes every second frame:

```text
PROCESS_EVERY_N_FRAMES = 2
```

This means the video still displays normally, but YOLO detection updates every 2 frames.

The free-space overlay was also made lighter:

```text
FREE_SPACE_OVERLAY_ALPHA = 0.16
```

This makes the video easier to inspect visually.

### Square-Metre Limitation

The system still measures space as a percentage by default.

To display approximate square metres, the code includes:

```python
TOTAL_AREA_SQM = None
```

If the real-world area visible in the camera view is known, set it like:

```python
TOTAL_AREA_SQM = 120.0
```

Then the display will show values in:

```text
sqm
```

This is only approximate unless the camera is calibrated using homography or real-world reference points.

### Current Result

The system now gives a clearer and more useful space analysis:

```text
count + occupied space + obstacle space + free space + total space + crowd level
```

Next recommended improvement:

```text
Create or estimate a correct usable-space mask for each video, then add real-world calibration for square-metre measurement.
```

## Phase 2D Step Started: Per-Video Usable-Space Mask

The next accuracy improvement is to create a mask specifically for:

```text
data/samples/crowd2.mp4
```

This is needed because using `space=full-frame` treats the entire video image as usable space.

That is acceptable for quick testing, but not accurate for final analysis.

### New Scripts

Added:

```text
scripts/extract_video_frame.py
scripts/draw_usable_mask.py
```

### Step 1: Extract a Reference Frame

Run:

```powershell
.\.venv\Scripts\python.exe scripts\extract_video_frame.py
```

This creates:

```text
data/samples/crowd2_reference.png
```

### Step 2: Draw the Usable Area

Run:

```powershell
.\.venv\Scripts\python.exe scripts\draw_usable_mask.py
```

Controls:

```text
Left click = add boundary point
s = save mask
u = undo last point
c = clear all points
q = quit
```

This creates:

```text
data/samples/crowd2_usable_mask.png
data/samples/crowd2_usable_mask_overlay.png
```

### Result

After saving `crowd2_usable_mask.png`, `run_video.py` will automatically use it.

The display should then change from:

```text
Masks: space=full-frame
```

to:

```text
Masks: space=manual
```

This will make obstacle space, free space, occupied space, and crowd level more accurate for the selected video.

## Phase 2E Step Completed: Run Different Videos Without Editing Code

The project was improved so `scripts/run_video.py` can accept command-line options.

This avoids manually editing the Python file every time a new video or mask is tested.

### Default Run

Run:

```powershell
.\.venv\Scripts\python.exe scripts\run_video.py
```

This uses the default values inside the script.

### Run a Specific Video and Mask

Example:

```powershell
.\.venv\Scripts\python.exe scripts\run_video.py --video data\samples\crowd3.mp4 --mask data\samples\crowd3_usable_mask.png
```

### Faster Run

If the video is slow, increase frame skipping and reduce YOLO image size:

```powershell
.\.venv\Scripts\python.exe scripts\run_video.py --video data\samples\crowd3.mp4 --mask data\samples\crowd3_usable_mask.png --frame-step 5 --imgsz 640
```

Meaning:

- `--frame-step 5`: YOLO analyzes every 5th frame
- `--imgsz 640`: YOLO uses a smaller inference size, which is faster but may miss small people

### More Accurate Run

If speed is acceptable and better detection is needed:

```powershell
.\.venv\Scripts\python.exe scripts\run_video.py --video data\samples\crowd3.mp4 --mask data\samples\crowd3_usable_mask.png --frame-step 2 --imgsz 960
```

### Approximate Square-Metre Run

If the visible camera area is known, pass it using:

```powershell
.\.venv\Scripts\python.exe scripts\run_video.py --video data\samples\crowd3.mp4 --mask data\samples\crowd3_usable_mask.png --area-sqm 120
```

This changes the display from percentages to approximate square metres.

This is still approximate unless proper camera calibration is done.

### Useful Options

```text
--video       Video file path
--mask        Usable-space mask path
--model       YOLO model name/path
--conf        YOLO confidence threshold
--iou         YOLO IOU threshold
--imgsz       YOLO inference image size
--frame-step  Process every Nth frame
--area-sqm    Approximate visible real-world area in square metres
```

### Result

The project is now easier to test with multiple videos:

```text
crowd2.mp4
crowd3.mp4
classroom.mp4
```

without changing Python source code each time.
