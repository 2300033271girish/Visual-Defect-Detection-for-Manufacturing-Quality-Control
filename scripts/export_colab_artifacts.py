"""
=============================================================================
AIML-26: Google Colab Artifact Exporter
=============================================================================
Run this script or notebook cell directly in your Google Colab environment to:
1. Extract normal reference patch features from /content/mvtec_reference_15 (or /content/mvtec)
2. Build L2-normalized memory_bank.npy and metadata.json for all 15 categories
3. Package them into /content/aiml26_mvtec15_artifacts.zip
4. (Optional) Copy directly to Google Drive /content/drive/MyDrive/aiml26_artifacts
"""

import os
import gc
import json
import zipfile
import shutil
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from sklearn.preprocessing import normalize
from datetime import datetime, timezone

# Colab Dataset paths
DATA_ROOT = "/content/mvtec_reference_15"
if not os.path.exists(DATA_ROOT):
    DATA_ROOT = "/content/mvtec"

OUTPUT_ROOT = "/content/aiml26_model_artifacts"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Export Device:", DEVICE)

# ResNet50 Backbone
try:
    import timm
    model = timm.create_model("resnet50", pretrained=True, features_only=True)
    use_timm = True
except ImportError:
    import torchvision.models as models
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    use_timm = False

model = model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@torch.inference_mode()
def extract_patch_features(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    if use_timm:
        features = model(tensor)
        layer2 = features[2]
        layer3 = features[3]
    else:
        activations = {}
        def get_hook(name):
            def hook(module, inp, out):
                activations[name] = out
            return hook
        h2 = model.layer2.register_forward_hook(get_hook("l2"))
        h3 = model.layer3.register_forward_hook(get_hook("l3"))
        _ = model(tensor)
        layer2 = activations["l2"]
        layer3 = activations["l3"]
        h2.remove()
        h3.remove()

    layer3 = F.interpolate(
        layer3,
        size=layer2.shape[-2:],
        mode="bilinear",
        align_corners=False
    )
    combined = torch.cat([layer2, layer3], dim=1)
    combined = combined.squeeze(0).permute(1, 2, 0).reshape(-1, combined.shape[-1])
    result = combined.cpu().numpy()

    del tensor
    del layer2
    del layer3
    del combined
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return result

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper"
]

def export_all():
    print("=" * 60)
    print("Starting Export of 15 Category Memory Banks")
    print("=" * 60)

    for idx, cat in enumerate(CATEGORIES, 1):
        train_folder = os.path.join(DATA_ROOT, cat, "train", "good")
        cat_out_dir = os.path.join(OUTPUT_ROOT, cat)
        os.makedirs(cat_out_dir, exist_ok=True)

        if not os.path.exists(train_folder):
            print(f"[{idx}/15] Warning: {train_folder} not found, skipping {cat}.")
            continue

        image_files = sorted([
            os.path.join(train_folder, f)
            for f in os.listdir(train_folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

        print(f"[{idx}/15] Processing '{cat}' ({len(image_files)} reference images)...")
        all_features = []
        for img_p in image_files:
            feats = extract_patch_features(img_p)
            feats = normalize(feats, norm="l2")
            all_features.append(feats)

        memory_bank = np.concatenate(all_features, axis=0).astype(np.float32)
        del all_features
        gc.collect()

        npy_path = os.path.join(cat_out_dir, "memory_bank.npy")
        np.save(npy_path, memory_bank)

        metadata = {
            "category": cat,
            "backbone": "resnet50",
            "pretrained_source": "imagenet",
            "input_size": [224, 224],
            "feature_layers": ["layer2", "layer3"],
            "patch_grid": [28, 28],
            "normalization": "l2",
            "distance_metric": "euclidean",
            "reference_image_count": len(image_files),
            "total_patches": int(memory_bank.shape[0]),
            "feature_dim": int(memory_bank.shape[1]),
            "creation_timestamp": datetime.now(timezone.utc).isoformat(),
            "code_version": "patchcore_v1_cp2",
            "source": "google_colab_export"
        }
        meta_path = os.path.join(cat_out_dir, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"  --> Saved '{cat}': {memory_bank.shape} to {npy_path}")

    # Create Zip Archive
    zip_path = "/content/aiml26_mvtec15_artifacts.zip"
    print(f"\nCompressing artifacts into {zip_path}...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(OUTPUT_ROOT):
            for file in files:
                abs_p = os.path.join(root, file)
                rel_p = os.path.relpath(abs_p, OUTPUT_ROOT)
                zipf.write(abs_p, arcname=os.path.join("models", rel_p))

    print(f"Export Complete! Download: {zip_path}")
    print("Extract this zip inside 'AIML-26/backend/' to replace models with your real Colab-trained artifacts.")

if __name__ == "__main__":
    export_all()
