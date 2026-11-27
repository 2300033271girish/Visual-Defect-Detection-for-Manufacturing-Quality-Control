# AIML-26 Evaluation & Metric Framework

## Evaluation Methodology

The evaluation pipeline measures detection and localization performance across the 15 MVTec AD benchmark categories:

1. **Image-Level AUROC**: Computed on continuous image anomaly scores across normal and defective test sets.
2. **Pixel-Level AUROC (Crucial Rule)**: Computed strictly on **continuous 2D anomaly maps** against binary ground-truth pixel masks (`000_mask.png`). Heatmap RGB colors are NOT used for AUROC calculation.
3. **Mean IoU (Intersection over Union)**: Overlap between predicted binary defect mask and ground truth mask.
4. **Mean Dice Score**: $(2 \times |P \cap G|) / (|P| + |G|)$ segmentation quality metric.
5. **Inference Latency breakdown**: Measured over 30 warmed-up trials for preprocessing, ResNet50 backbone forward pass, nearest-neighbor memory search, and CP2 localization.

## Historical Baseline Results (Colab Reference Experiments)

Historical Colab experiments saved under `experiments/` produced:

| Experiment Metric | Historical Value | Evaluation Note |
| :--- | :--- | :--- |
| Overall Mean Image AUROC | `0.918795` | Reference 15-category PatchCore baseline |
| Bottle CP1 Image AUROC | `0.998519` | ResNet50 L2+L3 baseline |
| Bottle CP1 Pixel AUROC | `~0.98147` | Evaluated on continuous anomaly map |
| Bottle CP2 Threshold-Optimized IoU | `0.5888` | Development search around threshold=180 |
| Bottle CP2 Threshold-Optimized Dice | `0.7294` | Development search around threshold=180 |

> [!IMPORTANT]
> Historical pixel-AUROC value `0.073698` from early Colab runs was caused by using heatmap RGB channels rather than continuous anomaly maps. The metric logic in `backend/app/evaluation/metrics.py` fixes this issue by consuming float32 continuous maps.

## Executing Dataset Evaluation

To execute evaluation on full MVTec dataset paths:

```bash
python evaluation/run_evaluation.py --dataset_root /path/to/mvtec --output_dir experiments/final_evaluation
```
