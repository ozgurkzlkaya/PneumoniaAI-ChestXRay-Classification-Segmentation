# Architecture

## Runtime

`app.py` loads Keras checkpoints locally. An uploaded image is prepared as RGB 224×224 for classification and grayscale 256×256 in [0,1] for segmentation. U-Net V3 uses a 0.5 threshold; masks are resized to the original image using nearest-neighbor interpolation. The B3 branch refines and expands the mask using `create_b2_expanded_dataset.py` and multiplies outside-mask RGB intensity by 0.50. Classification resizing uses TensorFlow bilinear interpolation. Preserve the existing model preprocessing.

The two fine-tuned MobileNetV2 branches output scores in NORMAL, BACTERIAL, VIRAL order. The final score is `0.5 * original + 0.5 * B3`; argmax selects the research label. Overlay opacity affects display only.

## Components

| Component | Responsibility |
|---|---|
| `app.py` | Upload, inference, comparisons, exports |
| `pages/1_Hata_Analizi.py` | Recorded error analysis and aggregate reports |
| `pages/2_Platform_Rehberi.py` | Research and usage guide |
| `medical_theme.py`, `medical_ui_enhancements.py` | Shared presentation |
| `scripts/` | Offline training, preprocessing and evaluation |

The interface can open without checkpoints, but inference requires all eight. Missing sample-level records disable dependent error-analysis sections. Raw training data are not required for inference on an uploaded image. Offline scripts may require additional manifests and datasets and can write outputs; inspect their arguments before execution.
