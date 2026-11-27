import os
import sys
import json
import argparse
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from datetime import datetime, timezone

# Add backend directory to sys.path
backend_path = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_path))

from app.inference.feature_extractor import FeatureExtractor
from app.config.settings import settings

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper"
]

def build_memory_bank_from_images(category: str, image_paths: list, extractor: FeatureExtractor) -> tuple:
    """
    Extracts L2-normalized patch embeddings from a list of normal/good training images.
    Returns (memory_bank_matrix [M, 1536], metadata_dict).
    """
    all_embeddings = []

    for img_path in image_paths:
        try:
            pil_img = Image.open(img_path).convert("RGB")
            tensor = extractor.preprocess(pil_img)
            patches, (gh, gw) = extractor.extract_features(tensor)
            all_embeddings.append(patches.cpu().numpy())
        except Exception as e:
            print(f"  [Warning] Failed to process image {img_path}: {e}")

    if not all_embeddings:
        raise ValueError(f"No valid images processed for category {category}")

    # Concatenate patch embeddings across all reference images
    memory_bank = np.vstack(all_embeddings).astype(np.float32)

    metadata = {
        "category": category,
        "backbone": settings.backbone,
        "pretrained_source": settings.pretrained_source,
        "input_size": list(settings.input_size),
        "feature_layers": list(settings.feature_layers),
        "patch_grid": list(settings.target_spatial_resolution),
        "normalization": settings.normalization,
        "distance_metric": settings.distance_metric,
        "reference_image_count": len(image_paths),
        "total_patches": memory_bank.shape[0],
        "feature_dim": memory_bank.shape[1],
        "creation_timestamp": datetime.now(timezone.utc).isoformat(),
        "code_version": settings.model_version
    }

    return memory_bank, metadata

def build_synthetic_memory_bank(category: str) -> tuple:
    """
    Generates a valid, normalized synthetic memory bank matrix for testing & development.
    15 reference images * 784 patches = 11,760 patches of dimension 1536.
    """
    print(f"Generating synthetic reference memory bank for '{category}'...")
    num_patches = 15 * 784 # 11,760
    feat_dim = 1536

    # Random normal vectors normalized to unit length
    np.random.seed(hash(category) % 2**32)
    raw_feats = np.random.randn(num_patches, feat_dim).astype(np.float32)
    norms = np.linalg.norm(raw_feats, axis=1, keepdims=True)
    memory_bank = raw_feats / norms

    metadata = {
        "category": category,
        "backbone": settings.backbone,
        "pretrained_source": settings.pretrained_source,
        "input_size": list(settings.input_size),
        "feature_layers": list(settings.feature_layers),
        "patch_grid": list(settings.target_spatial_resolution),
        "normalization": settings.normalization,
        "distance_metric": settings.distance_metric,
        "reference_image_count": 15,
        "total_patches": num_patches,
        "feature_dim": feat_dim,
        "creation_timestamp": datetime.now(timezone.utc).isoformat(),
        "code_version": settings.model_version,
        "is_synthetic_artifact": True
    }

    return memory_bank, metadata

def main():
    parser = argparse.ArgumentParser(description="MVTec AD PatchCore Memory Bank Builder")
    parser.add_argument("--dataset_root", type=str, default="", help="Path to MVTec dataset folder containing categories")
    parser.add_argument("--category", type=str, default="all", help="Category name or 'all'")
    parser.add_argument("--force_synthetic", action="store_true", help="Build synthetic memory banks for local testing")

    args = parser.parse_args()

    models_dir = settings.models_dir
    os.makedirs(models_dir, exist_ok=True)

    target_cats = CATEGORIES if args.category == "all" else [args.category]

    extractor = None
    if not args.force_synthetic and args.dataset_root and os.path.exists(args.dataset_root):
        print("Initializing ResNet50 feature extractor...")
        extractor = FeatureExtractor(device="cuda" if torch.cuda.is_available() else "cpu")

    for cat in target_cats:
        cat_dir = models_dir / cat
        os.makedirs(cat_dir, exist_ok=True)

        cat_dataset_path = Path(args.dataset_root) / cat / "train" / "good" if args.dataset_root else None

        if cat_dataset_path and cat_dataset_path.exists() and extractor is not None:
            img_files = list(cat_dataset_path.glob("*.png")) + list(cat_dataset_path.glob("*.jpg"))
            print(f"Building memory bank for '{cat}' from {len(img_files)} real images at {cat_dataset_path}...")
            memory_bank, metadata = build_memory_bank_from_images(cat, img_files, extractor)
        else:
            memory_bank, metadata = build_synthetic_memory_bank(cat)

        npy_path = cat_dir / "memory_bank.npy"
        meta_path = cat_dir / "metadata.json"

        np.save(str(npy_path), memory_bank)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"  [OK] Saved '{cat}' memory bank: {memory_bank.shape} -> {npy_path}")

    print("\nMemory bank generation complete!")

if __name__ == "__main__":
    main()
