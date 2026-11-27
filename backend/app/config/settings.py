import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional

# Define base directories relative to backend root
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
CONFIGS_DIR = BACKEND_DIR / "configs"
CONFIG_CATEGORIES_DIR = BACKEND_DIR / "config" / "categories"
MODELS_DIR = BACKEND_DIR / "models"
STATIC_DIR = BACKEND_DIR / "static"

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CONFIG_CATEGORIES_DIR, exist_ok=True)

def load_yaml(file_path: Path) -> Dict[str, Any]:
    if not file_path.exists():
        return {}
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def load_json(file_path: Path) -> Dict[str, Any]:
    if not file_path.exists():
        return {}
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f) or {}

class Settings:
    def __init__(self):
        self.model_config = load_yaml(CONFIGS_DIR / "model.yaml")
        self.thresholds_config = load_yaml(CONFIGS_DIR / "thresholds.yaml")
        self.categories_config = load_yaml(CONFIGS_DIR / "categories.yaml")
        self.deployment_config = load_yaml(CONFIGS_DIR / "deployment.yaml")

        self.backend_dir = BACKEND_DIR
        self.models_dir = MODELS_DIR
        self.static_dir = STATIC_DIR
        self.config_categories_dir = CONFIG_CATEGORIES_DIR

        # Model defaults (matches Colab ResNet50 L2+L3 setup)
        self.backbone = self.model_config.get("backbone", "resnet50")
        self.pretrained_source = self.model_config.get("pretrained_source", "imagenet")
        self.input_size = tuple(self.model_config.get("input_size", [224, 224]))
        self.feature_layers = self.model_config.get("feature_layers", ["layer2", "layer3"])
        self.target_spatial_resolution = tuple(self.model_config.get("target_spatial_resolution", [28, 28]))
        self.distance_metric = self.model_config.get("distance_metric", "euclidean")
        self.normalization = self.model_config.get("normalization", "l2")
        # In Colab notebook, anomaly score = float(np.max(patch_scores))
        self.scoring_strategy = "max"
        self.top_k_patches = 9
        self.model_version = self.model_config.get("model_version", "patchcore_v1_cp2")

        # Threshold defaults
        self.default_image_threshold = self.thresholds_config.get("default_image_threshold", 0.50)
        self.default_pixel_threshold = self.thresholds_config.get("default_pixel_threshold", 0.45)
        self.category_thresholds = self.thresholds_config.get("categories", {})

        # Categories list
        cat_list = self.categories_config.get("categories", [])
        self.categories = [c["id"] if isinstance(c, dict) else c for c in cat_list]
        self.category_details = cat_list

        # Deployment
        server_cfg = self.deployment_config.get("server", {})
        self.host = server_cfg.get("host", "0.0.0.0")
        self.port = server_cfg.get("port", 8000)
        self.cors_origins = server_cfg.get("cors_origins", ["*"])

    def get_category_config(self, category: str) -> Dict[str, Any]:
        """
        Loads config from backend/config/categories/<category>.json and
        OVERLAYS thresholds.yaml values on top so thresholds.yaml is always
        the authoritative source for image_threshold and pixel_threshold.
        """
        json_path = self.config_categories_dir / f"{category}.json"
        if json_path.exists():
            cfg = load_json(json_path)
        else:
            img_t, pix_t = self.get_category_threshold(category)
            cfg = {
                "category": category,
                "name": category.replace('_', ' ').title(),
                "type": "object",
                "enabled": True,
                "threshold_method": "fixed" if category == "bottle" else "otsu",
                "pixel_threshold": 180 if category == "bottle" else 128,
                "optimal_pixel_threshold": 180 if category == "bottle" else 128,
                "image_threshold": img_t,
                "gaussian_blur_kernel": [7, 7],
                "morphology_kernel_size": [5, 5],
                "min_box_area": 50
            }

        # Always override image_threshold and pixel_threshold from thresholds.yaml
        # so calibrated values are always used regardless of stale JSON values.
        yaml_cat = self.category_thresholds.get(category, {})
        if "image_threshold" in yaml_cat:
            cfg["image_threshold"] = float(yaml_cat["image_threshold"])
        if "pixel_threshold" in yaml_cat:
            cfg["pixel_threshold"] = int(yaml_cat["pixel_threshold"])
            cfg["optimal_pixel_threshold"] = int(yaml_cat["pixel_threshold"])
        if "threshold_method" in yaml_cat:
            cfg["threshold_method"] = yaml_cat["threshold_method"]
        if "min_box_area" in yaml_cat:
            cfg["min_box_area"] = int(yaml_cat["min_box_area"])
        return cfg

    def get_category_threshold(self, category: str) -> tuple[float, float]:
        """Returns (image_threshold, pixel_threshold) for a specific category."""
        cat_cfg = self.category_thresholds.get(category, {})
        img_t = cat_cfg.get("image_threshold", self.default_image_threshold)
        pix_t = cat_cfg.get("pixel_threshold", self.default_pixel_threshold)
        return float(img_t), float(pix_t)

settings = Settings()
