import os
import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

# Add backend to sys.path
backend_path = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_path))

from app.inference.feature_extractor import FeatureExtractor
from app.inference.memory_bank import MemoryBank
from app.inference.patchcore import PatchCoreDetector
from app.inference.anomaly_map import generate_anomaly_map
from app.inference.localization import process_localization
from app.evaluation.metrics import (
    compute_image_auroc,
    compute_pixel_auroc,
    compute_iou_and_dice,
    compute_latency_stats
)
from app.config.settings import settings

def run_dataset_evaluation(dataset_root: str, experiment_output_dir: Path, evaluate_cp2: bool = True):
    print(f"Starting Evaluation on MVTec AD dataset at: {dataset_root}")
    os.makedirs(experiment_output_dir, exist_ok=True)

    extractor = FeatureExtractor(device="cuda" if torch.cuda.is_available() else "cpu")
    detector = PatchCoreDetector(extractor)

    category_results = {}

    for cat in settings.categories:
        cat_dir = Path(dataset_root) / cat
        if not cat_dir.exists():
            print(f"[Skip] Category folder '{cat}' not found at {cat_dir}")
            continue

        mb = MemoryBank(category=cat)
        if not mb.load(settings.models_dir / cat):
            print(f"[Skip] Memory bank for '{cat}' not loaded")
            continue

        test_good_dir = cat_dir / "test" / "good"
        test_defect_dir = cat_dir / "test"

        image_scores = []
        image_labels = []
        continuous_maps = []
        gt_masks = []
        pred_masks = []
        latencies = []

        img_thresh, pix_thresh = settings.get_category_threshold(cat)

        # 1. Process Good Images (Normal)
        if test_good_dir.exists():
            for img_p in test_good_dir.glob("*.png"):
                pil_img = Image.open(img_p).convert("RGB")
                t0 = time.perf_counter()
                res = detector.predict(pil_img, mb, threshold=img_thresh)
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1000.0)

                image_scores.append(res["anomaly_score"])
                image_labels.append(0) # Normal

        # 2. Process Defective Images & Ground Truth Masks
        for defect_type_dir in test_defect_dir.iterdir():
            if not defect_type_dir.is_dir() or defect_type_dir.name == "good":
                continue
            gt_dir = cat_dir / "ground_truth" / defect_type_dir.name
            for img_p in defect_type_dir.glob("*.png"):
                pil_img = Image.open(img_p).convert("RGB")
                t0 = time.perf_counter()
                res = detector.predict(pil_img, mb, threshold=img_thresh)
                t1 = time.perf_counter()
                latencies.append((t1 - t0) * 1000.0)

                image_scores.append(res["anomaly_score"])
                image_labels.append(1) # Defective

                if evaluate_cp2 and gt_dir.exists():
                    mask_p = gt_dir / f"{img_p.stem}_mask.png"
                    if mask_p.exists():
                        gt_pil = Image.open(mask_p).convert("L")
                        gt_arr = (np.array(gt_pil) > 0).astype(np.uint8)

                        cmap = generate_anomaly_map(
                            patch_scores=res["patch_scores"],
                            spatial_grid=res["spatial_grid"],
                            target_size=pil_img.size[::-1]
                        )
                        loc_res = process_localization(
                            continuous_map=cmap,
                            orig_pil_img=pil_img,
                            pixel_threshold=pix_thresh
                        )

                        continuous_maps.append(cmap)
                        gt_masks.append(gt_arr)
                        pred_masks.append((loc_res["mask_bgr"][:, :, 0] > 0).astype(np.uint8))

        # Compute Category Metrics
        img_auroc = compute_image_auroc(image_scores, image_labels) if image_scores else 0.0
        pix_auroc = compute_pixel_auroc(continuous_maps, gt_masks) if continuous_maps else 0.0
        iou, dice = compute_iou_and_dice(pred_masks, gt_masks) if pred_masks else (0.0, 0.0)
        lat_stats = compute_latency_stats(latencies)

        category_results[cat] = {
            "image_auroc": round(img_auroc, 4),
            "pixel_auroc": round(pix_auroc, 4),
            "mean_iou": round(iou, 4),
            "mean_dice": round(dice, 4),
            "latency_p50_ms": round(lat_stats["p50"], 2),
            "latency_p95_ms": round(lat_stats["p95"], 2),
            "latency_p99_ms": round(lat_stats["p99"], 2),
            "sample_count": len(image_scores)
        }

        print(f"Category '{cat}': Image AUROC={img_auroc:.4f}, Pixel AUROC={pix_auroc:.4f}, IoU={iou:.4f}, Dice={dice:.4f}")

    # Summary Report
    all_img_aurocs = [v["image_auroc"] for v in category_results.values() if v["sample_count"] > 0]
    all_pix_aurocs = [v["pixel_auroc"] for v in category_results.values() if v["pixel_auroc"] > 0]

    report = {
        "overall_mean_image_auroc": round(float(np.mean(all_img_aurocs)), 4) if all_img_aurocs else 0.0,
        "overall_mean_pixel_auroc": round(float(np.mean(all_pix_aurocs)), 4) if all_pix_aurocs else 0.0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "categories": category_results
    }

    out_file = experiment_output_dir / "evaluation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved evaluation report to: {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MVTec AD PatchCore Evaluation Runner")
    parser.add_argument("--dataset_root", type=str, default="/content/mvtec", help="Path to MVTec dataset root")
    parser.add_argument("--output_dir", type=str, default="experiments/final_evaluation", help="Output directory for results")
    parser.add_argument("--cp1_only", action="store_true", help="Evaluate CP1 detection only")

    args = parser.parse_args()

    import torch
    run_dataset_evaluation(
        dataset_root=args.dataset_root,
        experiment_output_dir=Path(args.output_dir),
        evaluate_cp2=not args.cp1_only
    )
