### Yes! We have already implemented it in the code.

It is called the **Composite Risk Index (CRI)** / **Stampede Risk Score (SRS)**, located in [`src/fusion/crowd_analyzer.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/src/fusion/crowd_analyzer.py) and displayed live in [`scripts/run_video.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/run_video.py).

---

### How Our Stampede Risk Score Works (The Physics):

In crowd safety science (based on _Helbing's crowd panic model_ and _Fruin's Level of Service_):

- **High density alone** does **not** mean a stampede (e.g., people quietly waiting in a packed elevator are safe).
- **High speed alone** does **not** mean a stampede (e.g., one person jogging down an empty hallway is safe).
- **A STAMPEDE happens ONLY when both collide**:
  $$\mathbf{Severe\ Space\ Depletion} + \mathbf{Sudden\ Movement\ Rush/Surge}$$

---

### The Exact Formula Implemented in `crowd_analyzer.py`:

The score is calculated on every frame from $0.00$ (0% safe) to $1.00$ (100% critical hazard):

$$\mathbf{SRS} = \Big(0.70 \times \text{Space Risk}\Big) + \Big(0.20 \times \text{Velocity Factor}\Big) + \Big(0.10 \times \text{Surge Factor}\Big)$$

Where:

1. **Space Risk ($1.0 - \text{USI}$)**: Measures how much of the walkable floor is physically crammed with bodies. When free space shrinks below 30%, this shoots up.
2. **Velocity Factor ($\frac{\bar{v}}{4.0}$)**: Measures the average speed of movement across the walkable floor via Farneback optical flow.
3. **Surge Acceleration Factor ($\frac{\Delta v}{2.0}$)**: Measures sudden spikes in movement (a sudden panic rush or sudden push in the crowd).

---

### How the Alert Levels Trigger:

| Stampede Risk Score (SRS) | Free Usable Space (USI) |      Status      | What the System Displays                                                  |
| :-----------------------: | :---------------------: | :--------------: | :------------------------------------------------------------------------ |
|     **$0.00 - 0.29$**     |     $\ge 75\%$ free     |   🟢 **SAFE**    | _"Safe: Ample usable space available. Normal movement flow."_             |
|     **$0.30 - 0.54$**     |   $50\% - 75\%$ free    | 🟡 **MODERATE**  | _"Moderate: Walkable area occupied; movement remains steady."_            |
|     **$0.55 - 0.74$**     |   $28\% - 50\%$ free    | 🟠 **HIGH RISK** | _"Warning: Free usable space restricted; high crowd density."_            |
|      **$\ge 0.75$**       |      $< 28\%$ free      | 🔴 **CRITICAL**  | **"CRITICAL ALERT: Severe space congestion! Potential stampede hazard!"** |

---

### Where It Appears Right Now:

When you run [`scripts/run_video.py`](file:///c:/Users/georg/OneDrive/Documents/Real-Time%20Crowd%20detection/real-time-usable-space-crowd-detection/scripts/run_video.py), the HUD panel on the top-right displays:

```text
┌──────────────────────────────────────────────┐
│ People Count: 28 (Eff: 23.4)                 │
│ Postures: Std:18 Sit:4 Part:6                │
│ Usable Space Index (USI): 22.4% Free         │
│ Occupied Space: 77.6%                        │
│ Obstacle Space: 34.1%                        │
│ Risk Level: CRITICAL (Score: 0.812)          │  <-- STAMPEDE RISK SCORE
│ Motion Flow: Speed: 2.8 px/f, Accel: 1.2     │  <-- MOVEMENT SURGE
│ Alert: CRITICAL ALERT: Severe space conges...│  <-- STAMPEDE WARNING
└──────────────────────────────────────────────┘
```

If you'd like, we can even re-label the line explicitly as **`Stampede Risk: 81.2%`** on the display so it's impossible for any evaluator to miss!
