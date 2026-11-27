"""
build_full_banks_fast.py
========================
Builds dense memory banks for all 14 categories using ALL training images.
Key optimization: batch-processes images WITHOUT reloading ResNet50 for each.
Single model load, then processes all images in a tight loop.
Target: ~3000 patches per category from full training set (uniform subsample).
"""
import os, sys, glob, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image

ARCHIVE_ROOT  = r'c:\Users\giris\OneDrive\Desktop\archive (8)'
MODELS_ROOT   = r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\models'
TARGET_PATCHES = 3000

CATEGORIES = [
    'cable','capsule','carpet','grid','hazelnut','leather',
    'metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper'
]

# ── Load ResNet50 ONCE ────────────────────────────────────────────────────────
print('Loading ResNet50...', flush=True)
device = torch.device('cpu')
weights = models.ResNet50_Weights.DEFAULT
backbone = models.resnet50(weights=weights).to(device)
backbone.eval()

layer2_out = {}
layer3_out = {}

def hook2(module, inp, out): layer2_out['f'] = out
def hook3(module, inp, out): layer3_out['f'] = out

backbone.layer2.register_forward_hook(hook2)
backbone.layer3.register_forward_hook(hook3)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
print('ResNet50 ready.', flush=True)

def extract_patches(img_path):
    """Returns [784, 1536] float32 L2-normalized patch embeddings."""
    pil = Image.open(img_path).convert('RGB')
    t   = transform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        backbone(t)
    l2 = layer2_out['f']  # [1,512,28,28]
    l3 = layer3_out['f']  # [1,1024,14,14]
    l3u = F.interpolate(l3, size=(l2.shape[2], l2.shape[3]), mode='bilinear', align_corners=False)
    cat = torch.cat([l2, l3u], dim=1)   # [1,1536,28,28]
    _, C, H, W = cat.shape
    patches = cat.squeeze(0).permute(1,2,0).reshape(-1, C)  # [784, 1536]
    patches = F.normalize(patches, p=2, dim=1)
    return patches.numpy().astype(np.float32)

# ── Process each category ─────────────────────────────────────────────────────
print('=== Building Full Training Memory Banks ===', flush=True)
t_total = time.time()

for cat in CATEGORIES:
    train_dir  = os.path.join(ARCHIVE_ROOT, cat, 'train', 'good')
    img_files  = sorted(glob.glob(os.path.join(train_dir, '*.png')))
    if not img_files:
        print(f'[{cat}] SKIP - no images', flush=True)
        continue

    t0 = time.time()
    all_patches = [extract_patches(fp) for fp in img_files]
    bank = np.concatenate(all_patches, axis=0)  # [N*784, 1536]

    # Uniform subsample
    if len(bank) > TARGET_PATCHES:
        idx  = np.linspace(0, len(bank)-1, TARGET_PATCHES, dtype=int)
        bank = bank[idx]

    cat_dir   = os.path.join(MODELS_ROOT, cat)
    npy_path  = os.path.join(cat_dir, 'memory_bank.npy')
    meta_path = os.path.join(cat_dir, 'metadata.json')
    os.makedirs(cat_dir, exist_ok=True)
    np.save(npy_path, bank)

    meta = {
        'category': cat,
        'embedding_dimension': int(bank.shape[1]),
        'num_embeddings': int(len(bank)),
        'reference_image_count': len(img_files),
        'is_synthetic_artifact': False,
        'dataset_source': 'MVTec AD full training set',
        'extracted_at': time.strftime('%Y-%m-%dT%H:%M:%SZ')
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f'[{cat:12s}] {len(img_files):3d} imgs  {len(bank):5d} patches  {time.time()-t0:.1f}s', flush=True)

print(f'=== ALL DONE in {time.time()-t_total:.0f}s ===', flush=True)
