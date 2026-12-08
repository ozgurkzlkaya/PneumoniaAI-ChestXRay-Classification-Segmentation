# Scientific limitations and publication scope

- The 875-image validation set was reused during development; the 960-image test set was previously examined. No independent external clinical validation is established.
- Dataset integrity audits found one exact cross-split duplicate group, 29 within-split duplicate groups, 52 candidate identity overlaps and 51 candidate acquisition overlaps. A separate pHash audit reported 104 near-match candidates. These are distinct methods, not confirmed patient matches or additive counts.
- A 959-image sensitivity analysis removed one exact duplicate for the three baseline models only; it does not establish leakage-free ensemble performance.
- Pediatric data may not generalize to other ages, devices or institutions. Segmentation datasets are separate and do not establish pediatric mask accuracy.
- Model scores are not calibrated clinical probabilities. Grad-CAM is exploratory and does not establish causal reasoning or clinical localization.
- Conservative Group uses a separate 876-image test protocol. Do not rank it directly against the 960-image experiments.
- The current source tree excludes raw datasets, real radiograph figures and 20 historical sample-level CSVs. Those CSVs remain accessible in historical commits. A pattern audit of 43 historical CSV versions found sample identifiers/image filenames in 20 files, but no matches for the tested email or absolute-path patterns. This is not proof of anonymization or permission to redistribute.
- Some selected experiment outputs include sample-level numerical arrays; absence of explicit identifiers does not itself establish anonymity. Additional local records are required to reproduce all experiments and detailed error analysis.
- Dataset terms, checkpoint redistribution rights and group manuscript publication consent must be reviewed before further public distribution. No new license or clinical approval is asserted.
