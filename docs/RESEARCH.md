# Research results

Recorded experimental results checked against the revised manuscript (23 December 2026, V12; Turkish and English versions). This documentation update is not a new training run or independent validation. The full manuscript is not distributed here; no journal acceptance or publication is claimed.

## Classification dataset

| Split | NORMAL | BACTERIAL | VIRAL | Total |
|---|---:|---:|---:|---:|
| Train | 1089 | 1878 | 1054 | 4021 |
| Validation | 240 | 417 | 218 | 875 |
| Test | 254 | 485 | 221 | 960 |
| Total | 1583 | 2780 | 1493 | 5856 |

## Baseline classification (test n=960)

| Model | Accuracy | 95% CI | Macro F1 | 95% CI |
|---|---:|---|---:|---|
| CNN | 81.56% | 79.06–83.86% | 0.7726 | 0.7438–0.7991 |
| MobileNetV2 | 80.83% | 78.33–83.23% | 0.7868 | 0.7600–0.8129 |
| Fine-tuned MobileNetV2 | 81.98% | 79.58–84.27% | 0.8003 | 0.7734–0.8250 |

Paired McNemar comparisons: fine-tuned vs CNN p=0.783; fine-tuned vs MobileNetV2 p=0.108; MobileNetV2 vs CNN p=0.592. None establishes superiority at the conventional 0.05 threshold. Bootstrap intervals do not resolve patient-level dependence.

![Aggregate baseline confusion matrices](../assets/screenshots/baseline_confusion_matrices.png)

Recorded baseline test results (n=960).

## Segmentation (separate datasets)

| Model | Montgomery Dice (n=21) | IoU | Shenzhen Dice (n=86) | IoU |
|---|---:|---:|---:|---:|
| U-Net V1 | 0.9655 | 0.9335 | 0.8810 | 0.7953 |
| U-Net V2 | 0.7617 | 0.6250 | 0.9483 | 0.9033 |
| U-Net V3 | 0.9719 | 0.9454 | 0.9500 | 0.9064 |

These are mean image-level overlap metrics, not clinical accuracy. Segmentation reference masks are from different sources than the pediatric classification dataset.

## Uniform ablation validation (n=875)

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Original | 79.89% | 0.7975 |
| B2 hard mask | 63.31% | 0.6030 |
| B3 alpha 0.25 | 76.57% | 0.7681 |
| B3 alpha 0.50 | 77.71% | 0.7818 |
| Ensemble 50/50 | 80.34% | 0.8049 |

The older hard-mask Experiment B (66.74%, F1 0.6675) is a distinct protocol from B2. Hard masking reduced performance in these experiments; this does not establish that segmentation is universally harmful.

## Fixed ensemble test (n=960, previously examined)

| Method | Accuracy | Macro F1 | Viral recall |
|---|---:|---:|---:|
| Original | 80.21% | 0.7953 | 70.14% |
| B3 alpha 0.50 | 79.27% | 0.7863 | 69.68% |
| Ensemble 50/50 | 80.83% | 0.8010 | 70.59% |
| Ensemble + bias 0.02 | 81.15% | 0.8014 | 67.87% |

The deployed research interface uses the unbiased 50/50 method. The bias variant is exploratory. These models are distinct from the baseline comparison above. Grad-CAM and two-stage classification are exploratory research, not independent clinical validation or final inference features. See [limitations](LIMITATIONS.md).
