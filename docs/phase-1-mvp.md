# Phase 1: MVP Documentation

## Goal

Build a simple working prototype before starting heavy model training.

The MVP uses:

- Pretrained YOLO for person detection
- A manually created usable-space mask
- OpenCV for reading and displaying video
- A simple crowd-level rule based on number of people and usable-space ratio

This phase is meant to prove the project idea quickly.

## Step 1: Create the Project Structure

The project already had folders for:

- `data/samples`
- `scripts`
- `src`
- `configs`
- `models`
- `tests`
- `outputs`

Most files were empty at the start, so we treated the project as a scaffold.

### Issue Faced

The repository had a misspelled dependency file:

```text
requiremements.txt
```

### Fix

Created a proper dependency file:

```text
requirements.txt
```

with:

```text
ultralytics
opencv-python
numpy
pyyaml
```

## Step 2: Install Dependencies

Dependencies were installed using:

```powershell
pip install -r requirements.txt
```

or with the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Issue Faced

PowerShell showed an error because the project path contains spaces:

```text
Real-Time Crowd detection
```

PowerShell split the path incorrectly and tried to run only part of it.

### Fix

Used either:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

or quoted the full Python path with `&`:

```powershell
& "C:\Users\georg\OneDrive\Documents\Real-Time Crowd detection\real-time-usable-space-crowd-detection\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

### Result

The required packages were installed.

The pip update message was only a notice, not an error.

## Step 3: Add the Real-Time MVP Pipeline

The main MVP code was added to:

```text
scripts/run_video.py
```

This script does the following:

- Loads YOLO using `yolo11n.pt`
- Reads video from `data/samples/classroom.mp4`
- Reads usable-space mask from `data/samples/usable_mask.png`
- Detects people using YOLO class `0`
- Counts detected people
- Calculates usable-space ratio
- Calculates a simple crowd score
- Displays the annotated video with crowd status

### Crowd-Level Logic

The current rule is:

```text
crowd_score = people_count / max(usable_ratio, 0.01)
```

Then:

```text
LOW    = crowd_score < 10
MEDIUM = crowd_score < 25
HIGH   = crowd_score >= 25
```

### Result

The video pipeline ran successfully and displayed detected people.

## Step 4: Understand and Create `usable_mask.png`

`usable_mask.png` is a black-and-white image.

- White pixels mean usable/walkable space
- Black pixels mean non-usable space

The usable value shown in the video is calculated as:

```text
usable_ratio = white pixels in mask / total pixels in frame
```

So:

```text
Usable: 0.21
```

means:

```text
21% of the frame is marked as usable space
```

This is a ratio, not meters, square meters, or square feet.

### Important Note

In Phase 1, usable space is not detected automatically by AI.

It is manually provided through `usable_mask.png`.

Automatic usable-space detection comes later in Phase 2 using segmentation.

## Step 5: Generate a First Usable-Space Mask

A classroom reference image was saved to:

```text
data/samples/classroom_reference.png
```

A helper script was created:

```text
scripts/create_usable_mask.py
```

This script creates:

```text
data/samples/usable_mask.png
data/samples/usable_mask_overlay.png
```

The overlay image helps visually check the selected usable area.

### Issue Faced

Running Python through the virtual environment gave:

```text
Access is denied
```

when trying to pipe code directly into the venv Python executable.

### Fix

Created a normal helper script instead of piping code into Python:

```text
scripts/create_usable_mask.py
```

### Issue Faced

The system Python had a `cv2` module, but it was not the full OpenCV package.

It caused:

```text
AttributeError: module 'cv2' has no attribute 'imread'
```

### Fix

Changed the mask generator to use Pillow instead of OpenCV for image reading and drawing.

### Result

The usable-space mask and overlay were generated successfully.

The generated usable-space ratio was:

```text
0.211
```

which appears in the video as approximately:

```text
Usable: 0.21
```

## Step 6: Run the Video Pipeline

The expected video path is:

```text
data/samples/classroom.mp4
```

The script is run with:

```powershell
.\.venv\Scripts\python.exe scripts\run_video.py
```

or:

```powershell
python scripts\run_video.py
```

depending on which Python environment works correctly.

### Result

The video opened and YOLO detected people successfully.

The output showed:

```text
People: 7 | Usable: 0.21 | Crowd: HIGH
```

## Step 7: Understand YOLO Numbers on People

YOLO displays labels such as:

```text
person 0.85
person 0.61
person 0.87
```

These numbers are confidence scores.

Example:

```text
person 0.85
```

means YOLO is 85% confident that the detected object is a person.

They are not:

- Person IDs
- Crowd scores
- Head counts
- Distances

## Step 8: Fix the Video Display Window

### Issue Faced

The video was running, but only a corner of the frame was visible.

This happened because the video resolution was larger than the OpenCV display window/screen area.

### Fix

Updated `scripts/run_video.py` to:

- Create a resizable OpenCV window
- Resize only the displayed frame to fit within `1280x720`
- Keep detection running on the original full-resolution frame

### Result

The full video frame should now be visible while running the pipeline.

## Step 9: Fix VS Code Import Warnings

### Issue Faced

VS Code showed:

```text
import cv2 could not be resolved
from ultralytics import YOLO could not be resolved
```

### Cause

The code could run, so the packages were installed.

The issue was likely that VS Code/Pylance was using a different Python interpreter than the one used in the terminal.

### Fix

In VS Code:

1. Press `Ctrl + Shift + P`
2. Select `Python: Select Interpreter`
3. Choose:

```text
.venv\Scripts\python.exe
```

If warnings remain, reload VS Code.

## Final Result of Phase 1

Phase 1 MVP is working.

Current completed items:

- Dependencies installed
- YOLO model downloaded/available as `yolo11n.pt`
- Real-time video pipeline created in `scripts/run_video.py`
- Usable-space mask created as `data/samples/usable_mask.png`
- Mask overlay created as `data/samples/usable_mask_overlay.png`
- Video runs and detects people
- People count is displayed
- Usable-space ratio is displayed
- Crowd level is displayed as LOW, MEDIUM, or HIGH
- Display window was fixed to show the full frame

## Current Limitation

The usable-space mask must match the exact camera angle of the video.

If the video is from a different classroom angle than the reference image used to create the mask, the usable-space ratio may not be accurate.

For better accuracy, the next improvement is to create a mask from a frame taken directly from `data/samples/classroom.mp4`.

## Phase 1 Status

Phase 1 is complete as an MVP.

The project now proves the basic idea:

```text
crowd level = number of detected people compared against available usable space
```

Next recommended step:

```text
Refine the mask using a frame from the actual test video, then move to Phase 2 usable-space segmentation.
```
