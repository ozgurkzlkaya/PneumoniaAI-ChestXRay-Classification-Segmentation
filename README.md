# Pneumonia AI

![Pneumonia AI logo](assets/pneumonia_ai_logo.png)

**Deep learning for pediatric chest radiograph classification and lung segmentation**

[Türkçe](README_TR.md) · [Manuscript status](#academic-context) · [Research](docs/RESEARCH.md) · [Architecture](docs/ARCHITECTURE.md) · [Model setup](docs/MODEL_SETUP.md) · [Limitations](docs/LIMITATIONS.md)

An academic computer vision project developed at Fırat University. It investigates how lung segmentation and masking affect three-class classification (NORMAL, BACTERIAL, VIRAL), and integrates trained models into a Streamlit research interface.

> Research and education only. Not a clinical diagnostic system. Scores are not calibrated clinical probabilities.

## Research highlights

| Metric | Recorded result |
|---|---:|
| Classification dataset | 5,856 images |
| Fine-tuned MobileNetV2 test accuracy | 81.98% |
| Fine-tuned MobileNetV2 macro F1 | 0.8003 |
| U-Net V3 Montgomery mean Dice | 0.9719 |
| U-Net V3 Shenzhen mean Dice | 0.9500 |
| Original + B3 ensemble test accuracy | 80.83% |

The classification test set contains 960 images and the ablation validation set contains 875 images. These are separate experimental protocols, not a single benchmark. The test set was previously examined; patient-level independence is not established.

**Key finding:** In the common ablation validation protocol, hard masking reduced accuracy from 79.89% (original) to 63.31% (B2). The equal-weight Original + B3 ensemble reached 80.34% validation accuracy. On the fixed ensemble test protocol, it reached 80.83% versus 80.21% for the original branch; statistical superiority was not established. Improved lung-mask overlap does not necessarily improve classification. See [the complete experimental summary](docs/RESEARCH.md).

## Engineering and research features

- CNN, transfer learning and MobileNetV2 fine-tuning.
- U-Net lung segmentation, mask visualization and PNG export.
- Hard/soft masking ablations and equal-weight score fusion.
- Model comparisons, aggregate error analysis and calibration reports.
- Exploratory Grad-CAM, bootstrap confidence intervals and McNemar tests in the research study.
- Session-aware Streamlit interface with image hash checks and CSV exports.

## Application preview

![Historical error analysis interface](assets/screenshots/06_error_analysis.png)

Historical interface capture (1 November 2026): aggregate validation results, not clinical performance or a current UI acceptance test.

## Technology stack

Python 3.12 · TensorFlow 2.21 / Keras · Streamlit 1.65 · NumPy · pandas · Pillow · SciPy · scikit-learn · Matplotlib · Altair · OpenCV.

## Inference pipeline

```mermaid
flowchart TD
 A[Uploaded radiograph] --> B[Original RGB 224x224]
 A --> C[U-Net V3 grayscale 256x256]
 C --> D[Refined lung mask]
 D --> E[B3 soft masking alpha 0.50]
 E --> F[MobileNetV2 B3]
 B --> G[MobileNetV2 original]
 F --> H[Equal-weight score average]
 G --> H
 H --> I[Research class scores and exports]
```

The final interface uses a 50/50 ensemble, not the experimental bias-adjusted or two-stage variants.

## Quick start (Windows / Python 3.12)

```powershell
git clone https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation.git
Set-Location PneumoniaAI-ChestXRay-Classification-Segmentation
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Install the eight checkpoints using [Model setup](docs/MODEL_SETUP.md), then run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. The reference environment is Windows CPU, Python 3.12.2; other platforms are not verified.

## Repository scope

Source code, selected experiment outputs and the logo are tracked. Model checkpoints are distributed separately through [v1.0.0](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/tag/v1.0.0) and [v1.1.0](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/tag/v1.1.0). All eight required checkpoint digests matched the local files in the December 2026 audit. Raw datasets are not included. Sample-level reports are excluded from the current tree but remain in historical commits. Some error-analysis features require additional local records; see [limitations](docs/LIMITATIONS.md).

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Image analysis and inference |
| `pages/` | Error analysis and platform guide |
| `scripts/` | Training, evaluation and research utilities |
| `experiments/` | Selected recorded experiment outputs |
| `docs/` | Research and setup documentation |
| `requirements.txt` | Reference dependencies |

## Academic context

Collaborative research project, Fırat University, Computer Engineering, 2026.

**Manuscript title:** *Multi-Class Pneumonia Classification in Pediatric Chest Radiographs: Effects of Segmentation and Masking.*

The research manuscript was revised on 23 December 2026, with Turkish and English versions prepared. The [research results](docs/RESEARCH.md) have been checked against the revised manuscript. The full manuscript and patient-image figures are not distributed in this repository. Publication and redistribution permissions must be confirmed separately; no journal acceptance or publication is claimed.

## Application Dashboard

Current Streamlit research interface with image upload,
navigation and non-clinical use disclaimer.

![Pneumonia AI Dashboard](assets/screenshots/01_dashboard.png)

## Technical Validation

A clean Windows CPU environment successfully downloaded,
verified and executed all eight required model checkpoints.

[View the technical validation record](docs/VALIDATION.md)
