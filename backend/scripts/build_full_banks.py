"""
build_full_banks.py
===================
Build memory banks from ALL training images for all 14 non-bottle categories.
Subsamples to 3000 patches evenly so NN search stays fast.
Full training data = dense normal coverage = low normal scores = accurate PASS/DEFECT split.
"""
import os, sys, glob, json, time
import numpy as np
from PIL import Image

sys.path.insert(0, r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend')
from app.inference.feature_extractor import FeatureExtractor

ARCHIVE_ROOT = r'c:\Users\giris\OneDrive\Desktop\archive (8)'
MODELS_ROOT  = r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\models'
TARGET_PATCHES = 3000

CATEGORIES = [
    'cable','capsule','carpet','grid','hazelnut','leather',
    'metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper'
]

extractor = FeatureExtractor(device='cpu')
print('=== Building Full Training Memory Banks for 14 categories ===', flush=True)

for cat in CATEGORIES:
    train_dir = os.path.join(ARCHIVE_ROOT, cat, 'train', 'good')
    img_files = sorted(glob.glob(os.path.join(train_dir, '*.png')))
    if not img_files:
        print(f'[{cat}] SKIP - no training images found', flush=True)
        continue

    all_patches = []
    t0 = time.time()
    for fp in img_files:
        pil = Image.open(fp).convert('RGB')
        inp = extractor.preprocess(pil)
        feats, _ = extractor.extract_features(inp)
        all_patches.append(feats.numpy())

    bank = np.concatenate(all_patches, axis=0)

    # Uniform subsample to TARGET_PATCHES
    if len(bank) > TARGET_PATCHES:
        idx = np.linspace(0, len(bank) - 1, TARGET_PATCHES, dtype=int)
        bank = bank[idx]

    cat_dir  = os.path.join(MODELS_ROOT, cat)
    npy_path = os.path.join(cat_dir, 'memory_bank.npy')
    meta_path = os.path.join(cat_dir, 'metadata.json')

    os.makedirs(cat_dir, exist_ok=True)
    np.save(npy_path, bank.astype(np.float32))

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

    elapsed = time.time() - t0
    print(f'[{cat:12s}] {len(img_files):3d} imgs -> {len(bank):5d} patches  ({elapsed:.1f}s)', flush=True)

print('=== ALL DONE ===', flush=True)
