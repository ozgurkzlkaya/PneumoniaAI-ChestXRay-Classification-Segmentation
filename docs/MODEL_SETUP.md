# Model setup

Eight required checkpoints are available across existing Releases. The following SHA-256 values matched local files and GitHub asset metadata in the December 2026 audit. This is not a fresh download or inference test. Run from the repository root after confirming redistribution/access permissions.

| Model | Download | Expected relative path |
|---|---|---|
| Baseline CNN | [best_pneumonia_model.keras](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/best_pneumonia_model.keras) | `best_pneumonia_model.keras` |
| MobileNetV2 | [best_transfer_model.keras](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/best_transfer_model.keras) | `best_transfer_model.keras` |
| Fine-tuned MobileNetV2 | [best_finetuned_model.keras](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/best_finetuned_model.keras) | `best_finetuned_model.keras` |
| U-Net V3 | [best_segmentation_model_v3.keras](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/best_segmentation_model_v3.keras) | `best_segmentation_model_v3.keras` |
| Conservative Group | [conservative_control_finetuned.keras](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/conservative_control_finetuned.keras) | `experiments/conservative_group_training/control/best_finetuned.keras` |
| Original / A | [ablation_original_finetuned.keras](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/ablation_original_finetuned.keras) | `experiments/classification_ablation/original/best_finetuned.keras` |
| Hard mask / B | [ablation_masked_finetuned.keras](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/ablation_masked_finetuned.keras) | `experiments/classification_ablation/masked/best_finetuned.keras` |
| B3 alpha 0.50 | [ablation_b3_alpha050_finetuned.keras](https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.1.0/ablation_b3_alpha050_finetuned.keras) | `experiments/classification_ablation/b3_alpha050/best_finetuned.keras` |

## Download and verify (PowerShell)

The script refuses to overwrite a different existing checkpoint and verifies downloaded bytes before placing them.

```powershell
$ErrorActionPreference = "Stop"
$models = @(
    @{Path="best_pneumonia_model.keras"; Url="https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/best_pneumonia_model.keras"; SHA="09e01e8cb28128394acb4a251763aff2f51d3b2cd9db7887a9b123c2fd4640c9"},
    @{Path="best_transfer_model.keras"; Url="https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/best_transfer_model.keras"; SHA="f2afbb759ef77a58ac24963f1fe5df367a4dbd4e31ed4ad888a215b1f5cd6d54"},
    @{Path="best_finetuned_model.keras"; Url="https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/best_finetuned_model.keras"; SHA="ca7a01a5b0960509e39e9b18d4d42d38c67b9c8f088de9c670a8760c7e180eac"},
    @{Path="best_segmentation_model_v3.keras"; Url="https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/best_segmentation_model_v3.keras"; SHA="2ebfc5b0884ce6557f47088f71605245d206cc4d061b24a845cd324a720acd53"},
    @{Path="experiments/conservative_group_training/control/best_finetuned.keras"; Url="https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/conservative_control_finetuned.keras"; SHA="43a06b2c09183de3da0b63039611e97ea628c8340b48687f6f1f5361d7859c86"},
    @{Path="experiments/classification_ablation/original/best_finetuned.keras"; Url="https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/ablation_original_finetuned.keras"; SHA="f0b8786f4bb6ba691c3a9bd44f369cc5dce9eb75f22143c7b1c6e1d3f0ee4540"},
    @{Path="experiments/classification_ablation/masked/best_finetuned.keras"; Url="https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.0.0/ablation_masked_finetuned.keras"; SHA="d93f1917065596eba65a852f0a6cd5fe0bd1ddd1af116e6970ad1bc8266bbfda"},
    @{Path="experiments/classification_ablation/b3_alpha050/best_finetuned.keras"; Url="https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation/releases/download/v1.1.0/ablation_b3_alpha050_finetuned.keras"; SHA="3e22e3af074a9bdc6a5430da754f5f3cdcdb83381bbad08c050e4f684eb6adc9"}
 )
foreach ($m in $models) {
    if (Test-Path -LiteralPath $m.Path) {
        if ((Get-FileHash -LiteralPath $m.Path -Algorithm SHA256).Hash -ne $m.SHA) { throw "Existing file mismatch: $($m.Path)" }
    } else {
        $parent = Split-Path -Parent $m.Path
        if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
        $tmp = "$($m.Path).download"
        if (Test-Path -LiteralPath $tmp) { throw "Temporary file exists: $tmp" }
        Invoke-WebRequest -Uri $m.Url -OutFile $tmp
        if ((Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $m.SHA) { throw "Download hash mismatch: $tmp" }
        Move-Item -LiteralPath $tmp -Destination $m.Path
    }
    Write-Host "PASS $($m.Path)"
}
```

The original branch and Experiment A share one checkpoint. The B3 checkpoint is in v1.1.0, not v1.0.0. Do not substitute the hard-mask model. The other four released checkpoints are not required for this runtime and were not part of the eight-file hash comparison.
