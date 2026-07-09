## Hand Motion Generator (Blender Add-on) -- Installation & Dependencies

This folder includes `hand_motion_generator.zip`, a Blender add-on. The add-on takes an input BVH and generates an output BVH with hand motion added (saved as `{input_name}_add_hand.bvh` in the same directory).

---

## 1) Install the Blender Add-on

### Option A: Install from ZIP inside Blender (recommended)

- **1. Open Blender**
- **2. Open Add-ons settings**: `Edit > Preferences > Add-ons`
- **3. Click Install...**: select `hand_motion_generator.zip` from this folder
- **4. Enable the add-on**: find **Hand Motion Generator** and check it on
- **5. Open the panel**: in the 3D View, press `N` to open the sidebar, then go to the **Hand Motion** tab
  (location: `View3D > Sidebar > Hand Motion`)

### Option B: Manually copy to the addons folder (optional)

- **1. Unzip `hand_motion_generator.zip`**
- **2. Copy the extracted `hand_motion_generator/` folder into Blender's addons directory**

Common addons locations (replace `<version>` with your Blender version, e.g. `3.6` / `4.0`):

- **macOS**: `~/Library/Application Support/Blender/<version>/scripts/addons/`
- **Windows**: `%APPDATA%\\Blender Foundation\\Blender\\<version>\\scripts\\addons\\`
- **Linux**: `~/.config/blender/<version>/scripts/addons/`

Then go back to Blender: `Edit > Preferences > Add-ons`, search for **Hand Motion Generator**, and enable it.

---

## 2) Install torch / scipy / numpy into Blender's Python

The add-on requires Python dependencies: `torch`, `scipy`, `numpy`.

Important: **Blender ships its own Python**. Packages installed into your system Python may not be visible to Blender. The steps below install dependencies into Blender's bundled Python.

### 2.1 Find Blender's Python executable (most reliable)

In Blender, switch to the **Scripting** workspace, open **Python Console**, and run:

```python
import sys
print(sys.executable)
```

Copy the printed path (we'll refer to it as `<BLENDER_PYTHON>` below).

### 2.2 Install dependencies via pip (run in your system terminal)

Open a terminal (macOS/Linux Terminal, Windows PowerShell) and run:

```bash
"<BLENDER_PYTHON>" -m ensurepip --upgrade
"<BLENDER_PYTHON>" -m pip install --upgrade pip
```

Install `numpy` and `scipy`:

```bash
"<BLENDER_PYTHON>" -m pip install --upgrade numpy scipy
```

Install `torch`:

```bash
"<BLENDER_PYTHON>" -m pip install --upgrade torch
```

If you need a specific build (CPU vs CUDA, etc.), use the official PyTorch install selector to generate the correct command:

- [PyTorch Get Started](https://pytorch.org/get-started/locally/)

If you hit permission errors (common when Blender is installed under system locations), try installing to your user site-packages:

```bash
"<BLENDER_PYTHON>" -m pip install --user --upgrade numpy scipy torch
```

### 2.3 Verify from inside Blender

Back in Blender's **Python Console**, run:

```python
import numpy, scipy, torch
print("numpy:", numpy.__version__)
print("scipy:", scipy.__version__)
print("torch:", torch.__version__)
```

If there are no errors, you're good to go.

---

## 3) Minimal Usage

- **Open panel**: `View3D > Sidebar > Hand Motion`
- **Select BVH**: `Input BVH`
- **Buttons**:
  - **Load Original**: import the original BVH
  - **Load Body Only**: import a version with hands removed (clean body motion)
  - **Generate Hand Motion**: generate AI hand motion and import into the scene
- **Output file**: `{filename}_add_hand.bvh` will be created next to your input BVH

---

## 4) Supported Skeletons & Cross-Topology

Our method natively supports different body proportions, skeleton topologies, and unit scales. However, because joint naming conventions, joint ordering, and measurement units vary across BVH sources, a **retargeting mapping file** is required before inference.

**Pre-built mappings** are provided for:
- **SMPL-based skeletons** (e.g., AMASS, HunyuanMotion outputs)
- **Vicon motion-capture skeletons**

For other skeleton formats, you can create a mapping file following the provided examples. A small utility is included to assist with mapping generation and automatic scale normalization.

> **Common errors when loading BVH files** (e.g., missing joints, unexpected joint order, unit mismatches) are typically resolved by specifying the correct mapping file.

---

## 5) Editing Workflow

The add-on reads BVH files **from disk** rather than directly from the Blender scene graph. Edits made through Blender's native curve editor or pose tools are **not** automatically reflected in the generation pipeline.

**Recommended workflow:**
1. Prepare or edit the body motion and **export as a BVH file**
2. Run the add-on to generate hand motion
3. Import the output BVH (`*_add_hand.bvh`) back into Blender for further refinement

For best results, start from the provided example files or BVH exports from standard motion-capture pipelines.

---

## 6) Recommended Inputs & Known Limitations

Our prior generalizes well to a wide range of in-the-wild body motions, including outputs from text-to-motion models such as **HunyuanMotion** and **Kimodo**.

However, for body motions that are **highly out-of-distribution** -- particularly those with physically implausible root trajectories (e.g., floating, teleporting, or unnaturally fast root translation) that violate typical motion-capture conventions -- the model may fall back to average hand poses.

**Tips for best results:**
- Use body motions from motion-capture systems or established text-to-motion generators
- Ensure the root joint trajectory is physically plausible (grounded, smooth)
- If your input BVH produces average/static hands, check that the skeleton scale and root motion are reasonable

> **Performance:** the add-on generates 9000 frames in ~15 seconds on a MacBook CPU. Text/attribute conditioning is currently demonstrated offline and is not integrated into the add-on.

---

## Troubleshooting

- **Missing torch/scipy errors**: you likely installed packages into the wrong Python. Re-run the commands in Section 2 using Blender's `sys.executable`.
- **No CUDA on macOS (Apple Silicon)**: expected. The add-on will fall back to CPU (slower).
- **BVH load errors / wrong skeleton**: make sure you are using the correct mapping file for your skeleton topology (see Section 4).
- **Average/static hand poses on unusual inputs**: the body motion may be too far out-of-distribution. Try using a more standard motion source (see Section 6).
