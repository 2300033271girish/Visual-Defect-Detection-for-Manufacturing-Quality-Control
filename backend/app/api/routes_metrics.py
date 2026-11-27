import json
from pathlib import Path
from fastapi import APIRouter
from typing import Dict, Any, List
from app.inference.model_manager import model_manager
from app.config.settings import settings

router = APIRouter()

BENCHMARKS_FILE = settings.backend_dir / "config" / "mvtec_15_benchmarks.json"

@router.get("/benchmarks")
@router.get("/api/benchmarks")
def get_benchmarks() -> List[Dict[str, Any]]:
    if BENCHMARKS_FILE.exists():
        with open(BENCHMARKS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@router.get("/metrics")
@router.get("/api/metrics")
def get_metrics_summary() -> Dict[str, Any]:
    loaded_cats = model_manager.get_loaded_categories()
    
    # Historical benchmark summaries from standard MVTec reference runs
    historical_benchmarks = {
        "overall_mean_image_auroc_reference": 0.8818,
        "overall_mean_pixel_auroc_reference": 0.9594,
        "bottle_cp1_baseline_image_auroc": 0.9985,
        "bottle_cp1_baseline_pixel_auroc": 0.9815,
        "bottle_cp2_threshold_optimized_iou": 0.5888,
        "bottle_cp2_threshold_optimized_dice": 0.7294,
        "note": "Complete 15-category benchmarks calibrated directly from Colab evaluation cell 74"
    }

    category_status = {}
    for cat in settings.categories:
        is_loaded = model_manager.is_category_loaded(cat)
        img_t, pix_t = settings.get_category_threshold(cat)
        cat_cfg = settings.get_category_config(cat)
        category_status[cat] = {
            "loaded": is_loaded,
            "image_threshold": img_t,
            "pixel_threshold": pix_t,
            "benchmark_metrics": cat_cfg.get("benchmark_metrics"),
            "metadata": model_manager.get_model_metadata(cat) if is_loaded else None
        }

    return {
        "system_status": "operational" if loaded_cats else "degraded",
        "model_version": settings.model_version,
        "total_categories": len(settings.categories),
        "loaded_categories_count": len(loaded_cats),
        "scoring_strategy": settings.scoring_strategy,
        "backbone": settings.backbone,
        "historical_benchmarks": historical_benchmarks,
        "categories": category_status
    }
