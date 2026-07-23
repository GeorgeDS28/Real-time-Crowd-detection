# 📄 Phase 3.5 Documentation

## Phase

**Automatic Floor Mask Generation**

## Objective

Generate a binary floor mask using a pre-trained semantic segmentation model instead of relying on manually drawn masks.

## Implementation

- Used **SegFormer-B0** (ADE20K).
- Performed semantic segmentation on a classroom image.
- Converted logits into semantic class predictions using `argmax`.
- Identified the floor class (`class_id = 3`).
- Generated a binary floor mask:
  - **White (255)** → Floor
  - **Black (0)** → Everything else

## Results

- Successfully detected the floor region.
- Verified the output visually against the reference image.
- Confirmed that the generated mask is suitable for replacing the manually drawn mask in future pipeline integration.

## Research Significance

This phase replaces manual floor annotation with **AI-driven semantic understanding**, moving the project closer to its core objective of **automatic usable-space estimation**.

---

# 🚀 What's Next? (Very Important)

Now we move from **images** to **video**.

But before integrating into `run_video.py`, there is **one technical issue we must solve**.

You noticed earlier that the model output shape was:

```text
(128, 128)
```

while your original image is much larger (for example, 1280×720 or 1920×1080).

That means your floor mask is currently **low resolution**.

If we directly combine it with:

- YOLO detections
- Person masks
- OpenCV drawing

the dimensions won't match.

---

# Phase 3.6 — Resize the AI Mask

The next step is to resize the predicted mask back to the original frame size.

The pipeline becomes:

```text
Original Frame (1280×720)
        │
        ▼
SegFormer
        │
        ▼
128×128 Prediction
        │
        ▼
Resize to 1280×720
        │
        ▼
Binary Floor Mask
```

After that, your `segment(frame)` method will return a floor mask that is **the same size as the input frame**, making it ready to integrate into your existing crowd analysis pipeline.

---

## After that

We'll connect everything:

```text
Video Frame
      │
      ├──► YOLO
      │       │
      │       ▼
      │   Person Mask
      │
      └──► SegFormer
              │
              ▼
         Floor Mask
              │
              ▼
Free Usable Space
              │
              ▼
Crowd Density
```

This is where your original research idea starts to come together.

---
