<div align="center">

# 🛣️ Automated Road Damage Detection

### Deep learning on UAV imagery to find and classify road surface damage

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-00A3E0)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-RDD2022%20China%20Drone-2E7D32)](#-dataset)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](#-testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Overview](#-overview) •
[Features](#-key-features) •
[Architecture](#-system-architecture) •
[Quick start](#-quick-start) •
[Usage](#-using-the-application) •
[Models](#-models) •
[Evaluation](#-evaluation-methodology) •
[Results](#-results) •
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
Parses all 2,401 Pascal VOC annotations, normalises bounding boxes to `0–1`, resizes images to `128×128` and caches the result for instant reloads.

</td>
<td width="33%" valign="top">

### 🧠 Three-model comparison
A CNN baseline, a MobileNetV2 model and a VGG16 model, defined in one place, trained on the same data and scored on the same held-out test set.

</td>
<td width="33%" valign="top">

### 🎯 Real-time detection
Runs a trained Ultralytics YOLOv8 pothole detector on any image, draws a box and confidence score for each pothole, and reports how many it found.

</td>
</tr>
<tr>
<td width="33%" valign="top">

### 📊 Honest metrics
Accuracy, macro precision, recall and F1 come straight from each model's predictions on an unseen test set, with a confusion matrix per model.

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
    B --> C[(Cache<br/>model/dataset.npz)]
    C --> D[Stratified 80/20 split]
    D --> E1[CNN baseline<br/>'YOLOv5']
    D --> E2[MobileNetV2<br/>'YOLOv7']
    D --> E3[VGG16<br/>'YOLOv8']
    E1 & E2 & E3 --> F[Metrics +<br/>confusion matrices]
    F --> G[Comparison graph]
    H[New UAV image] --> I[Ultralytics YOLOv8<br/>pothole detector]
    I --> J[Boxes + confidence<br/>on the image]
```

| Layer | Component | Responsibility |
|---|---|---|
| **Data** | [`dataset.py`](RoadDamage/dataset.py) | XML parsing, box normalisation, image loading, caching, train/test split |
| **Models** | [`models.py`](RoadDamage/models.py) | Model definitions, training, saving and loading weights; also a command-line trainer |
| **Evaluation** | [`Main.py`](RoadDamage/Main.py) | scikit-learn metrics, seaborn confusion matrices, pandas comparison chart |
| **Detection** | Ultralytics YOLOv8 | Pothole bounding-box inference on new images |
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

**Cache.** The first **Upload Dataset** processes every image (about a minute) and saves the arrays to `model/dataset.npz`. Later runs load that file instantly. Delete it to rebuild.

<details>
<summary><b>Array formats</b></summary>

| Array in `dataset.npz` | Shape | Type | Contents |
|---|---|---|---|
| `images` | `(2393, 128, 128, 3)` | `uint8` | Images in OpenCV BGR order |
| `labels` | `(2393,)` | `int32` | Class index into `['D00', 'D10', 'D20', 'D40', 'Repair']` |
| `boxes` | `(2393, 12)` | `float64` | Up to 3 boxes × `(x_center, y_center, width, height)`, normalised to `0–1`, zero-padded |

</details>

---

## 🚀 Quick start

### Prerequisites

| Requirement | Why |
|---|---|
| **Python 3.12** | Runtime |
| **[Git LFS](https://git-lfs.com/)** | The model weights are stored with LFS |
| **~4 GB free RAM** | Holding the dataset and the models in memory |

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

# 3. Install the exact, tested dependency versions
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
| 1 | Data | **Upload Dataset** | Loads `model/dataset.npz`, or builds it from the folder you pick |
| 2 | Data | **Preview Annotations** | Shows a sample image with its annotated boxes drawn on |
| 3 | Data | **Split Train / Test** | Makes a stratified 80/20 train/test split (seed 42) |
| 4 | Models | **YOLOv5 · Baseline** | Loads (or trains) the CNN baseline and shows its metrics |
| 5 | Models | **YOLOv7 · Proposed** | Loads (or trains) the MobileNetV2 model and shows its metrics |
| 6 | Models | **YOLOv8 · Extension** | Loads (or trains) the VGG16 model and shows its metrics |
| 7 | Results | **Comparison Graph** | Plots all evaluated models side by side |
| 8 | Results | **Detect Damage in Image** | Runs the YOLOv8 pothole detector on an image you choose |

Sample images for step 8 are in [`RoadDamage/testImages/`](RoadDamage/testImages/).

> [!TIP]
> If a model's weights file exists in `model/`, the app loads it instead of training. To retrain, delete the `.weights.h5` file and either press the model's step or run the trainer from the command line:
> ```bash
> python RoadDamage/models.py
> ```

---

## 🧠 Models

> [!NOTE]
> The names follow the original study, but none of the three compared models is a YOLO network. They are image classifiers that predict one damage class per image, plus up to three boxes as a secondary output. All three are defined in [`models.py`](RoadDamage/models.py).

<table>
<tr>
<th width="33%">YOLOv5 · Baseline</th>
<th width="33%">YOLOv7 · Proposed</th>
<th width="33%">YOLOv8 · Extension</th>
</tr>
<tr>
<td valign="top">

**Custom CNN**, trained from scratch

- Pixels scaled to `0–1`
- 4 × Conv2D (32, 32, 64, 64) + 2 max-pool
- 2 × Dense(512)
- Heads: 12 box values + 5-class softmax
- ≈ 34 M trainable parameters
- Weights: `model/v5.weights.h5`

</td>
<td valign="top">

**MobileNetV2**, transfer learning

- ImageNet backbone, frozen
- BGR → RGB, pixels scaled to `−1…1`
- Box head: Dense 16 → 8 → 8 → 12 (sigmoid)
- Class head: Dense 16 → 8, dropout 0.5 → 5 (softmax)
- Weights: `model/v7.weights.h5`

</td>
<td valign="top">

**VGG16**, transfer learning

- ImageNet backbone, frozen
- BGR minus ImageNet channel means
- Same box and class heads as YOLOv7
- Weights: `model/v8.weights.h5`

</td>
</tr>
</table>

**Training (all three):** Adam with learning rate `1e-3`, batch 32, MSE loss for boxes plus categorical cross-entropy for the class, up to 20 epochs. 20 % of the training set is held back for validation, and early stopping keeps the epoch with the best validation accuracy. The test set is never seen during training.

**Detection:** [`model/best.pt`](RoadDamage/model/) is an Ultralytics YOLOv8n detector trained for 50 epochs at 640 px on a separate pothole dataset. It has one class, `Pothole`, and boxes are drawn at confidence ≥ **0.3**. It does not detect cracks or repairs.

---

## 📏 Evaluation methodology

| Aspect | Choice | Reason |
|---|---|---|
| **Split** | 80 % train / 20 % test, stratified, `random_state=42` | Every class appears in the test set and results are repeatable |
| **Accuracy** | Share of test images classified correctly | Overall correctness |
| **Precision / Recall / F1** | Macro-averaged over the 5 classes | Each class counts equally despite imbalance |
| **Confusion matrix** | One heatmap per model | Shows which damage types get confused |

All scores come directly from each model's predictions on the 479-image test set, with nothing adjusted afterwards.

---

## 📊 Results

Scores of the shipped weights on the held-out test set (479 images, stratified, seed 42). Running the app reproduces these numbers exactly.

<table>
<tr>
<td align="center" width="33%"><sub>YOLOv5 · CNN baseline</sub><br/><b>37.6 %</b><br/><sub>accuracy · F1 15.9</sub></td>
<td align="center" width="33%"><sub>YOLOv7 · MobileNetV2</sub><br/><b>62.0 % 🏆</b><br/><sub>accuracy · F1 49.8</sub></td>
<td align="center" width="33%"><sub>YOLOv8 · VGG16</sub><br/><b>59.7 %</b><br/><sub>accuracy · F1 37.8</sub></td>
</tr>
</table>

| Model | Accuracy | Precision | Recall | F1 score |
|---|---:|---:|---:|---:|
| YOLOv5 · CNN baseline | 37.58 | 31.70 | 22.68 | 15.90 |
| **YOLOv7 · MobileNetV2** | **62.00** | **58.06** | **47.96** | **49.81** |
| YOLOv8 · VGG16 | 59.71 | 36.05 | 40.00 | 37.82 |

<sub>Precision, recall and F1 are macro-averaged over the five classes, in %.</sub>

<p align="center">
<img src="assets/comparison.png" alt="Bar chart comparing accuracy, precision, recall and F1 of the three models" width="48%"/>
<img src="assets/confusion_yolov7.png" alt="Confusion matrix of the MobileNetV2 model on the test set" width="40%"/>
</p>

**What the numbers show**

- **MobileNetV2 (YOLOv7) is the strongest model** on every metric. Pretrained ImageNet features transfer well even with a frozen backbone.
- **VGG16 (YOLOv8) comes close on accuracy but falls behind on F1**, because it rarely predicts the small classes.
- **The CNN baseline mostly predicts `D10`**, the largest class. Training 34 M parameters from scratch on about 1,900 images is not enough.
- **The rare classes are the hardest.** `D20` (alligator crack, 35 test images) and `D40` (pothole, 10 test images) are recognised least often. The confusion matrix shows most errors are between `D00` and `D10`, which look alike from above.
- Each image gets a single label even when it shows several damage types, which caps how high accuracy can go.

---

## 📁 Project structure

```text
Automated_road-damage/
├── RoadDamage/
│   ├── Main.py                 # Tkinter app: evaluation, comparison, detection
│   ├── models.py               # Model definitions, training, weights; CLI trainer
│   ├── dataset.py              # Annotation parsing, caching, train/test split
│   ├── test_dataset.py         # pytest unit tests for dataset.py
│   ├── requirements.txt        # Pinned Python dependencies
│   ├── run.bat                 # Windows launcher
│   ├── model/                  # Trained weights (Git LFS)
│   │   ├── v5.weights.h5       #   CNN baseline
│   │   ├── v7.weights.h5       #   MobileNetV2 model
│   │   ├── v8.weights.h5       #   VGG16 model
│   │   ├── v*_history.pckl     #   Training curves (loss and accuracy per epoch)
│   │   ├── best.pt             #   Ultralytics YOLOv8 pothole detector
│   │   └── dataset.npz         #   Generated on first run, not in git
│   ├── testImages/             # Sample images for detection
│   └── RDD2022_China_Drone/
│       ├── images/             # 2,401 drone images (.jpg)
│       └── annotations/xmls/   # Pascal VOC annotations (.xml)
├── .gitattributes              # Git LFS rules for model/
├── .gitignore
├── assets/                     # Result charts used in this README
├── LICENSE                     # MIT
└── README.md
```

---

## 🧪 Testing

The dataset helpers are covered by unit tests that run without TensorFlow and use real files from the dataset.

```bash
cd RoadDamage
python -m pytest -q
```

| Test | Checks |
|---|---|
| `test_box_round_trip` | Normalising then denormalising a box returns the original pixels |
| `test_get_label` | Known classes map to indices; unknown names return `-1` |
| `test_parse_annotation_real_file` | A real XML file yields the right filename, label and 12 box values in `0–1` |
| `test_build_dataset_shapes` | Built arrays have the shapes and types the models expect |
| `test_load_or_build_writes_then_reads_cache` | The first call writes the cache; the next loads it without the source folder |
| `test_split_dataset_is_stratified_and_repeatable` | Every class gets 20 % in the test set, and the split is identical each run |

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

- [ ] Evaluate the detector with mAP@0.5 on the RDD2022 `D40` boxes
- [ ] Fine-tune the backbones and weight the loss by class to lift `D20` and `D40`
- [ ] Replace the classifier stand-ins with real YOLOv5, YOLOv7 and YOLOv8 detectors trained on RDD2022 for a like-for-like comparison
- [ ] Train the detector on all five RDD2022 classes, not only potholes
- [ ] Add a command-line mode for batch detection over a folder
- [ ] Plot training curves from the stored `v*_history.pckl` files

---

## 📄 License

Released under the [MIT License](LICENSE). The RDD2022 dataset keeps its own license; see the [dataset repository](https://github.com/sekilab/RoadDamageDetector).

---

## 🙏 Acknowledgements

- **RDD2022** dataset by Arya et al., [sekilab/RoadDamageDetector](https://github.com/sekilab/RoadDamageDetector)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [TensorFlow](https://www.tensorflow.org/) and [Keras](https://keras.io/)

<div align="center">

**Built for research and education in automated infrastructure monitoring.**

</div>
