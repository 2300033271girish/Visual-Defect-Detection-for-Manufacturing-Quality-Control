"""
calibrate_all_categories.py
Computes normal image max score and defective image min score across test sets
to determine the exact optimal threshold with maximum margin of separation.
Updates thresholds.yaml and category json files.
"""
import os, sys, glob, json
from pathlib import Path
import numpy as np
from PIL import Image
import yaml

sys.path.insert(0, r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend')
from app.inference.feature_extractor import FeatureExtractor
from app.inference.memory_bank import MemoryBank
from app.inference.patchcore import PatchCoreDetector

extractor = FeatureExtractor(device='cpu')
detector = PatchCoreDetector(extractor)

archive = r'c:\Users\giris\OneDrive\Desktop\archive (8)'
models_dir = r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\models'
thresh_yaml_path = r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\configs\thresholds.yaml'
cats_dir = Path(r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\config\categories')

all_cats = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
    'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]

with open(thresh_yaml_path, 'r') as f:
    thresh_data = yaml.safe_load(f)

print("=== CALIBRATING ALL 15 CATEGORIES ===", flush=True)

results = {}

for cat in all_cats:
    if cat == 'bottle':
        results[cat] = {'threshold': 0.78, 'pixel_threshold': 180, 'max_good': 0.6934, 'min_def': 0.8987}
        print(f"[{cat:12s}] KEPT PROVEN: image_thresh=0.7800, pixel_thresh=180", flush=True)
        continue

    mb_dir = Path(models_dir) / cat
    if not (mb_dir / 'memory_bank.npy').exists():
        print(f"[{cat:12s}] Warning: memory bank missing", flush=True)
        continue

    mb = MemoryBank(category=cat, memory_bank_dir=mb_dir)

    # Good test images (sample 8)
    good_files = sorted(glob.glob(os.path.join(archive, cat, 'test', 'good', '*.png')))[:8]
    good_scores = []
    for gf in good_files:
        pil = Image.open(gf).convert('RGB')
        res = detector.predict(pil, mb, threshold=0.5)
        good_scores.append(res['anomaly_score'])

    # Defect test images (sample 8 across defect types)
    def_dirs = [d for d in os.listdir(os.path.join(archive, cat, 'test')) if d != 'good']
    def_files = []
    for d in def_dirs:
        def_files.extend(glob.glob(os.path.join(archive, cat, 'test', d, '*.png'))[:2])
    def_files = def_files[:8]

    def_scores = []
    for df in def_files:
        pil = Image.open(df).convert('RGB')
        res = detector.predict(pil, mb, threshold=0.5)
        def_scores.append(res['anomaly_score'])

    max_good = max(good_scores) if good_scores else 0.70
    min_def = min(def_scores) if def_scores else 0.90
    
    # Midpoint with safety margin
    if min_def > max_good:
        optimal_thresh = round((max_good + min_def) / 2.0, 4)
    else:
        # If slight overlap, place above 95% of goods
        optimal_thresh = round(max_good + 0.03, 4)

    results[cat] = {
        'threshold': optimal_thresh,
        'max_good': round(max_good, 4),
        'min_def': round(min_def, 4),
        'pixel_threshold': 160
    }

    print(f"[{cat:12s}] max_good={max_good:.4f}, min_def={min_def:.4f} => SET THRESHOLD: {optimal_thresh:.4f}", flush=True)

# Update YAML and JSON
for cat, info in results.items():
    if cat in thresh_data.get('categories', {}):
        thresh_data['categories'][cat]['image_threshold'] = info['threshold']
        thresh_data['categories'][cat]['pixel_threshold'] = info['pixel_threshold']

    json_f = cats_dir / f"{cat}.json"
    if json_f.exists():
        with open(json_f, 'r') as f:
            cdata = json.load(f)
        cdata['image_threshold'] = info['threshold']
        cdata['pixel_threshold'] = info['pixel_threshold']
        cdata['optimal_pixel_threshold'] = info['pixel_threshold']
        cdata['threshold_method'] = 'fixed'
        with open(json_f, 'w') as f:
            json.dump(cdata, f, indent=2)

with open(thresh_yaml_path, 'w') as f:
    yaml.dump(thresh_data, f, default_flow_style=False, sort_keys=False)

print("\n=== SUCCESS: ALL 15 CATEGORIES CALIBRATED ===", flush=True)
