# Technical Validation

## Validation record

- Date: December 8, 2026
- Platform: Windows, CPU execution
- Python: 3.12.2
- TensorFlow: 2.21.0
- Keras: 3.16.0
- Streamlit: 1.65.0
- NumPy: 1.26.2
- OpenCV: 4.11.0.86

## Clean environment verification

The staged repository source was exported into an isolated
temporary directory. A new Python virtual environment was
created and dependencies were installed from requirements.txt.

The existing pip download cache was used.

| Validation | Result |
|---|---|
| Isolated source export | PASS |
| New virtual environment | PASS |
| Requirements installation | PASS |
| pip check | PASS |
| GitHub Release downloads | 8/8 PASS |
| SHA-256 verification | 8/8 PASS |
| Model loading | 8/8 PASS |
| Synthetic input inference | 8/8 PASS |
| Output shape verification | 8/8 PASS |
| Finite output verification | 8/8 PASS |
| Ensemble arithmetic | PASS |
| Streamlit server startup | PASS |
| Manual interface observation | No issue reported |

## Model verification

| Model | Input | Output | Result |
|---|---|---|---|
| Baseline CNN | 224x224x3 | 3 classes | PASS |
| MobileNetV2 | 224x224x3 | 3 classes | PASS |
| Fine-tuned MobileNetV2 | 224x224x3 | 3 classes | PASS |
| U-Net V3 | 256x256x1 | 256x256x1 | PASS |
| Conservative Group | 224x224x3 | 3 classes | PASS |
| Original A | 224x224x3 | 3 classes | PASS |
| Hard Mask B | 224x224x3 | 3 classes | PASS |
| B3 Alpha 0.50 | 224x224x3 | 3 classes | PASS |

All eight checkpoints were downloaded from the existing
GitHub Releases and matched their expected SHA-256 hashes.

## Documentation verification

The initial six-document package passed UTF-8 validation
and all 15 checked local Markdown links resolved correctly.
Additional visual assets were integrated afterward.

## Scope and limitations

- This is a local technical smoke test, not clinical validation.
- Synthetic zero-valued inputs were used for model inference.
- The ensemble arithmetic test does not validate the full
  image preprocessing and segmentation pipeline.
- Research accuracy metrics were not independently reproduced.
- Manual interface observation is not exhaustive UI testing.
- Native Windows GPU acceleration was not tested.
- Dependency installation used cached packages.
- No independent security or licensing certification is claimed.
- Redistribution permissions remain subject to review.

See [Research Results](RESEARCH.md),
[Model Setup](MODEL_SETUP.md), and
[Limitations](LIMITATIONS.md).
