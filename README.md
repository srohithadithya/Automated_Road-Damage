<div align="center">

# 🛣️ Automated Road Damage Detection

### Deep learning on UAV imagery to find and classify road surface damage

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-00A3E0)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-RDD2022%20China%20Drone-2E7D32)](#-dataset)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](#-testing)

[Overview](#-overview) •
[Features](#-key-features) •
[Architecture](#-system-architecture) •
[Quick start](#-quick-start) •
[Usage](#-using-the-application) •
[Models](#-models) •
[Evaluation](#-evaluation-methodology) •
[Structure](#-project-structure)

</div>

---

## 📖 Overview

Inspecting roads by hand is slow, costly and risky for the people doing it. Drones (UAVs) can photograph long stretches of road in minutes, but someone still has to find the damage in thousands of images.

This project automates that step. A desktop application loads drone images from the **RDD2022 China Drone** dataset, trains and evaluates three deep learning models, compares them side by side, and runs **YOLOv8 object detection** on new images to draw boxes around damaged road.

It was built as a research and teaching project: every stage, from raw XML annotations to the final comparison chart, can be run and inspected from one window.

---

## ✨ Key features

<table>
<tr>
<td width="33%" valign="top">

### 📂 Dataset pipeline
Parses Pascal VOC XML annotations, normalises bounding boxes to `0–1`, resizes images to `128×128` and caches the result as NumPy arrays for instant reloads.

</td>
<td width="33%" valign="top">

### 🧠 Three-model comparison
Trains or loads a CNN baseline, a MobileNetV2 transfer-learning model and a YOLOv8 extension, then scores each one on the same held-out test set.

</td>
<td width="33%" valign="top">

### 🎯 Real-time detection
Runs a trained Ultralytics YOLOv8 model on any image, draws a box and confidence score for each damaged region, and reports how many it found.

</td>
</tr>
<tr>
<td width="33%" valign="top">

### 📊 Honest metrics
Accuracy, macro precision, recall and F1 come straight from each model's predictions, with a confusion matrix per model.

</td>
<td width="33%" valign="top">

### 📈 Visual comparison
A grouped bar chart puts every model's four metrics side by side, so the trade-offs are visible at a glance.

</td>
<td width="33%" valign="top">

### 🖥️ One-window GUI
A clean, light Tkinter interface with grouped steps, ✓ progress marks, a status bar and in-window error messages. Sharp on high-DPI screens.

</td>
</tr>
</table>

---

## 🏗️ System architecture

```mermaid
flowchart LR
    A[RDD2022 images<br/>+ XML annotations] --> B[dataset.py<br/>parse · normalise · resize]
    B --> C[(Cached arrays<br/>X1 · Y1 · Z1 .npy)]
    C --> D[Stratified 80/20 split]
    D --> E1[CNN baseline<br/>'YOLOv5']
    D --> E2[MobileNetV2<br/>'YOLOv7']
    D --> E3[Keras model<br/>'YOLOv8']
    E1 & E2 & E3 --> F[Metrics +<br/>confusion matrices]
    F --> G[Comparison graph]
    H[New UAV image] --> I[Ultralytics YOLOv8<br/>best.pt]
    I --> J[Boxes + confidence<br/>on the image]
```

| Layer | Component | Responsibility |
|---|---|---|
| **Data** | [`dataset.py`](RoadDamage/dataset.py) | XML parsing, box normalisation, image loading and resizing |
| **Models** | [`Main.py`](RoadDamage/Main.py) | Model definitions, training, loading saved weights, prediction |
| **Evaluation** | [`Main.py`](RoadDamage/Main.py) | scikit-learn metrics, seaborn confusion matrices, pandas comparison chart |
| **Detection** | Ultralytics YOLOv8 | Bounding-box inference on new images |
| **Interface** | Tkinter | Buttons for each step and a log panel for results |

---

## 🗂️ Dataset

The project uses the **China Drone** subset of the [Road Damage Dataset 2022 (RDD2022)](https://github.com/sekilab/RoadDamageDetector), which contains drone photographs of road surfaces with Pascal VOC annotations.

<table>
<tr>
<td align="center"><b>2,401</b><br/>annotated images</td>
<td align="center"><b>512 × 512</b><br/>source resolution</td>
<td align="center"><b>5</b><br/>damage classes</td>
<td align="center"><b>128 × 128</b><br/>model input size</td>
</tr>
</table>

| Code | Damage type | Description | Images* |
|---|---|---|---:|
| `D00` | Longitudinal crack | Crack running along the direction of travel | 792 |
| `D10` | Transverse crack | Crack running across the road | 845 |
| `D20` | Alligator crack | Interconnected cracks forming a mesh pattern | 174 |
| `D40` | Pothole | Bowl-shaped hole in the road surface | 52 |
| `Repair` | Repaired area | Patched or resurfaced section | 530 |

<sub>* Images are labelled by their first annotated object. 2,393 of the 2,401 images have a usable label; the rest are skipped. The classes are imbalanced, which is why the split is stratified and the metrics are macro-averaged.</sub>

**Cached subset.** The repository ships `model/X1.npy`, `Y1.npy` and `Z1.npy`: a balanced sample of **200 images (40 per class)** that the app loads by default. Delete those three files to rebuild the arrays from the full dataset.

<details>
<summary><b>Array formats</b></summary>

| File | Shape | Type | Contents |
|---|---|---|---|
| `X1.npy` | `(N, 128, 128, 3)` | `uint8` | Images in OpenCV BGR order |
| `Y1.npy` | `(N,)` | `int32` | Class index into `['D00', 'D10', 'D20', 'D40', 'Repair']` |
| `Z1.npy` | `(N, 12)` | `float64` | Up to 3 boxes × `(x_center, y_center, width, height)`, normalised to `0–1`, zero-padded |

</details>

---

## 🚀 Quick start

### Prerequisites

| Requirement | Why |
|---|---|
| **Python 3.12** | Runtime |
| **[Git LFS](https://git-lfs.com/)** | The model weights and cached arrays (≈ 650 MB) are stored with LFS |
| **~4 GB free RAM** | Loading the larger Keras models |

### Installation

```bash
# 1. Clone and download the large files
git clone https://github.com/srohithadithya/Automated_road-damage.git
cd Automated_road-damage
git lfs pull

# 2. Create an isolated environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r RoadDamage/requirements.txt
```

> [!IMPORTANT]
> Use a fresh virtual environment. TensorFlow, scikit-learn and pandas are compiled against specific NumPy versions, and mixing them with a newer global NumPy fails with `numpy.dtype size changed`.

### Launch

```bash
python RoadDamage/Main.py
```

On Windows you can also double-click **`RoadDamage/run.bat`**. The app sets its own working folder, so it runs correctly from any directory.

---

## 🖱️ Using the application

The window has a step sidebar on the left and an output panel on the right. Work through the steps from top to bottom. Each step needs the one before it, and finished steps turn green with a ✓. The status bar at the bottom shows what is running, and any error appears in the output panel instead of closing the app.

| # | Section | Step | What it does |
|:-:|---|---|---|
| 1 | Data | **Upload Dataset** | Loads the cached arrays, or builds them from the folder you pick |
| 2 | Data | **Preview Annotations** | Shows a sample image with its annotated boxes drawn on |
| 3 | Data | **Split Train / Test** | Makes a stratified 80/20 train/test split (seed 42) |
| 4 | Models | **YOLOv5 · Baseline** | Trains or loads the CNN baseline and shows its metrics |
| 5 | Models | **YOLOv7 · Proposed** | Trains or loads the MobileNetV2 model and shows its metrics |
| 6 | Models | **YOLOv8 · Extension** | Loads the YOLOv8 Keras model and shows its metrics |
| 7 | Results | **Comparison Graph** | Plots all evaluated models side by side |
| 8 | Results | **Detect Damage in Image** | Runs YOLOv8 detection on an image you choose |

Sample images for step 8 are in [`RoadDamage/testImages/`](RoadDamage/testImages/).

> [!TIP]
> If a model's weights file exists in `model/`, the app loads it instead of training. Delete the file to retrain from scratch. Training runs for 20 epochs with Adam and saves the best checkpoint.

---

## 🧠 Models

> [!NOTE]
> The names follow the original study. Only the detection step uses a true YOLO architecture; the three compared models are image classifiers with an extra box-regression output.

<table>
<tr>
<th width="33%">YOLOv5 — Baseline</th>
<th width="33%">YOLOv7 — Proposed</th>
<th width="33%">YOLOv8 — Extension</th>
</tr>
<tr>
<td valign="top">

**Custom CNN** trained from scratch

- 4 × Conv2D (32, 32, 64, 64) + 2 max-pool
- 2 × Dense(512)
- Heads: 12 box values + 5-class softmax
- Loss: MSE + categorical cross-entropy
- Adam, lr `1e-3`
- Weights: `model/v5.hdf5`

</td>
<td valign="top">

**MobileNetV2** transfer learning

- ImageNet-pretrained backbone
- Box head: Dense 16 → 8 → 8 → 12 (sigmoid)
- Class head: Dense 16 → 8 with dropout 0.5 → 5 (softmax)
- Adam, lr `1e-4`
- Weights: `model/v7.hdf5`

</td>
<td valign="top">

**Two parts**

- **Evaluation:** Keras model `model/v8_model.hdf5`, scored like the other two
- **Detection:** Ultralytics YOLOv8 `model/best.pt`, which draws boxes on new images
- Detection threshold: confidence ≥ **0.3**

</td>
</tr>
</table>

---

## 📏 Evaluation methodology

| Aspect | Choice | Reason |
|---|---|---|
| **Split** | 80 % train / 20 % test, stratified, `random_state=42` | Every class appears in the test set and results are repeatable |
| **Accuracy** | Share of test images classified correctly | Overall correctness |
| **Precision / Recall / F1** | Macro-averaged over the 5 classes | Each class counts equally despite imbalance |
| **Confusion matrix** | One heatmap per model | Shows which damage types get confused |

All scores come directly from each model's predictions on the test set. Results depend on the trained weights and the split, so run the app to get the current numbers rather than relying on figures from earlier versions.

---

## 📁 Project structure

```text
Automated_road-damage/
├── RoadDamage/
│   ├── Main.py                 # Tkinter app: training, evaluation, comparison, detection
│   ├── dataset.py              # Annotation parsing, box conversion, dataset building
│   ├── test_dataset.py         # pytest unit tests for dataset.py
│   ├── requirements.txt        # Python dependencies
│   ├── run.bat                 # Windows launcher
│   ├── model/                  # Weights and cached arrays (Git LFS)
│   │   ├── v5.hdf5             #   CNN baseline
│   │   ├── v7.hdf5             #   MobileNetV2 model
│   │   ├── v7.pckl             #   MobileNetV2 training history
│   │   ├── v8_model.hdf5       #   YOLOv8 Keras evaluation model
│   │   ├── best.pt             #   Ultralytics YOLOv8 detector
│   │   └── X1.npy, Y1.npy, Z1.npy  # cached images, labels, boxes
│   ├── testImages/             # Sample images for detection
│   └── RDD2022_China_Drone/
│       ├── images/             # 2,401 drone images (.jpg)
│       └── annotations/xmls/   # Pascal VOC annotations (.xml)
├── .gitattributes              # Git LFS rules for model/
├── .gitignore
└── README.md
```

---

## 🧪 Testing

The dataset helpers are covered by unit tests that run without TensorFlow, including one that parses real files from the dataset.

```bash
cd RoadDamage
python -m pytest -q
```

| Test | Checks |
|---|---|
| `test_box_round_trip` | Normalising then denormalising a box returns the original pixels |
| `test_get_label` | Known classes map to indices; unknown names return `-1` |
| `test_parse_annotation_real_file` | A real XML file yields the right filename, label and 12 box values in `0–1` |
| `test_build_dataset_matches_cached_format` | Built arrays match the shape and type of the cached ones |

---

## 🛠️ Troubleshooting

<details>
<summary><b><code>ValueError: numpy.dtype size changed</code></b></summary>

Your installed NumPy is newer than the one TensorFlow, scikit-learn or pandas was built against. Create a fresh virtual environment and reinstall from `requirements.txt`.
</details>

<details>
<summary><b>Model files are tiny or fail to load</b></summary>

Git LFS did not download them, so you have small pointer files instead. Run `git lfs install` and then `git lfs pull`.
</details>

<details>
<summary><b>"Please run '…' first."</b></summary>

The buttons depend on each other. Run **Upload Dataset**, then **Split Train / Test**, before any model.
</details>

<details>
<summary><b>The comparison graph shows only some models</b></summary>

It plots the models you have run in this session. Run all three model steps first.
</details>

---

## 🗺️ Roadmap

- [ ] Evaluate YOLOv8 detection with mAP@0.5 on the annotated boxes
- [ ] Replace the classifier stand-ins with real YOLOv5 and YOLOv7 detectors for a like-for-like comparison
- [ ] Add a command-line mode for batch detection over a folder
- [ ] Save training curves from the stored history files

---

## 🙏 Acknowledgements

- **RDD2022** dataset by Arya et al., [sekilab/RoadDamageDetector](https://github.com/sekilab/RoadDamageDetector)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [TensorFlow](https://www.tensorflow.org/) and [Keras](https://keras.io/)

<div align="center">

**Built for research and education in automated infrastructure monitoring.**

</div>
