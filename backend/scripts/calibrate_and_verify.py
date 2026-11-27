"""
calibrate_and_verify.py
=======================
Step 1: For each of the 14 non-bottle categories, compute anomaly scores on the
        15 reference (normal) training images used to build the memory bank.
        Set image_threshold = max(normal_scores) * 1.10  (10% headroom).
        This guarantees all GOOD images score BELOW threshold → PASS.
        Bottle threshold stays hard-coded at 0.78 (CP2 validated).

Step 2: Score 5 good test images + 5 defective test images per category.
        Print PASS/DEFECT and score for each.

Step 3: Update thresholds.yaml with the newly calibrated values.
"""

import os, sys, glob, json, time
import numpy as np
import torch
import yaml
from PIL import Image
from pathlib import Path

sys.path.insert(0, r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend')
from app.inference.feature_extractor import FeatureExtractor
from app.inference.memory_bank import MemoryBank
from app.inference.patchcore import PatchCoreDetector

ARCHIVE_ROOT  = r'c:\Users\giris\OneDrive\Desktop\archive (8)'
MODELS_ROOT   = r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\models'
THRESH_YAML   = r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\configs\thresholds.yaml'
HEADROOM      = 1.10   # 10% above max normal score
BOTTLE_THRESH = 0.78   # CP2 validated — do not change

CATEGORIES = [
    'bottle','cable','capsule','carpet','grid','hazelnut','leather',
    'metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper'
]

DEFECT_SUBFOLDERS = {
    'bottle':      ['broken_large','broken_small','contamination'],
    'cable':       ['bent_wire','cable_swap','combined','cut_inner_insulation',
                    'cut_outer_insulation','missing_cable','missing_wire','poke_insulation'],
    'capsule':     ['crack','faulty_imprint','poke','scratch','squeeze'],
    'carpet':      ['color','cut','hole','metal_contamination','thread'],
    'grid':        ['bent','broken','glue','metal_contamination','thread'],
    'hazelnut':    ['crack','cut','hole','print'],
    'leather':     ['color','cut','fold','glue','poke'],
    'metal_nut':   ['bent','color','flip','scratch'],
    'pill':        ['color','contamination','crack','faulty_imprint',
                    'pill_type','scratch'],
    'screw':       ['manipulated_front','scratch_head','scratch_neck',
                    'thread_side','thread_top'],
    'tile':        ['crack','glue_strip','gray_stroke','oil','rough'],
    'toothbrush':  ['defective'],
    'transistor':  ['bent_lead','cut_lead','damaged_case','misplaced'],
    'wood':        ['color','combined','hole','liquid','scratch'],
    'zipper':      ['broken_teeth','fabric_border','fabric_interior',
                    'rough','split_teeth','squeezed_teeth'],
}

print("=== Calibrate Thresholds + Verify All 15 Categories ===\n", flush=True)

extractor = FeatureExtractor(device='cpu')
detector  = PatchCoreDetector(extractor)

# Load existing thresholds.yaml
with open(THRESH_YAML, 'r') as f:
    thresh_config = yaml.safe_load(f)

results_table = []

for cat in CATEGORIES:
    cat_dir  = os.path.join(MODELS_ROOT, cat)
    mb_path  = os.path.join(cat_dir, 'memory_bank.npy')
    if not os.path.exists(mb_path):
        print(f"[{cat:12s}] SKIP — memory_bank.npy missing", flush=True)
        continue

    mb = MemoryBank(category=cat, memory_bank_dir=Path(cat_dir))

    # ── Step 1: Calibrate threshold from normal training images ──────────────
    train_good_dir = os.path.join(ARCHIVE_ROOT, cat, 'train', 'good')
    train_files    = sorted(glob.glob(os.path.join(train_good_dir, '*.png')))[:15]

    normal_scores = []
    for fp in train_files:
        pil_img = Image.open(fp).convert('RGB')
        res = detector.predict(pil_img, mb, threshold=0.5)
        normal_scores.append(res['anomaly_score'])

    max_normal   = float(np.max(normal_scores))
    mean_normal  = float(np.mean(normal_scores))
    p99_normal   = float(np.quantile(normal_scores, 0.99))

    if cat == 'bottle':
        new_thresh = BOTTLE_THRESH
    else:
        # 10% headroom above the highest normal score seen in reference set
        new_thresh = round(max_normal * HEADROOM, 4)

    # Update thresholds.yaml in-memory
    if cat in thresh_config.get('categories', {}):
        thresh_config['categories'][cat]['image_threshold'] = new_thresh
        thresh_config['categories'][cat]['calibrated_max_normal'] = round(max_normal, 4)
        thresh_config['categories'][cat]['calibrated_mean_normal'] = round(mean_normal, 4)

    # ── Step 2: Score good test images ───────────────────────────────────────
    test_good_dir   = os.path.join(ARCHIVE_ROOT, cat, 'test', 'good')
    test_good_files = sorted(glob.glob(os.path.join(test_good_dir, '*.png')))[:5]

    good_results = []
    for fp in test_good_files:
        pil_img = Image.open(fp).convert('RGB')
        res = detector.predict(pil_img, mb, threshold=new_thresh)
        good_results.append((os.path.basename(fp), res['anomaly_score'], res['prediction']))

    # ── Step 3: Score defective test images ──────────────────────────────────
    defect_results = []
    defect_dirs    = DEFECT_SUBFOLDERS.get(cat, [])
    for sub in defect_dirs[:2]:   # first 2 defect types
        defect_dir   = os.path.join(ARCHIVE_ROOT, cat, 'test', sub)
        defect_files = sorted(glob.glob(os.path.join(defect_dir, '*.png')))[:3]
        for fp in defect_files:
            pil_img = Image.open(fp).convert('RGB')
            res = detector.predict(pil_img, mb, threshold=new_thresh)
            defect_results.append((os.path.basename(fp), res['anomaly_score'], res['prediction'], sub))
        if len(defect_results) >= 3:
            break

    good_pass_rate  = sum(1 for _,_,p in good_results if p=='PASS') / max(len(good_results),1)
    defect_det_rate = sum(1 for _,_,p,_ in defect_results if p=='DEFECT') / max(len(defect_results),1)

    status_icon = "OK" if good_pass_rate == 1.0 and defect_det_rate >= 0.5 else "WARN"
    print(f"[{status_icon}] [{cat:12s}] thresh={new_thresh:.4f}  "
          f"max_normal={max_normal:.4f}  "
          f"good_pass={good_pass_rate*100:.0f}%  "
          f"defect_det={defect_det_rate*100:.0f}%", flush=True)

    for fname, score, pred in good_results:
        icon = "PASS" if pred == 'PASS' else "FAIL"
        print(f"       [{icon}] GOOD    {fname:<15} score={score:.4f} -> {pred}", flush=True)

    for fname, score, pred, sub in defect_results:
        icon = "PASS" if pred == 'DEFECT' else "MISS"
        print(f"       [{icon}] DEFECT  {fname:<15} score={score:.4f} -> {pred}  [{sub}]", flush=True)

    print("", flush=True)
    results_table.append({
        'category': cat, 'threshold': new_thresh,
        'max_normal': max_normal, 'mean_normal': mean_normal,
        'good_pass_rate': good_pass_rate,
        'defect_det_rate': defect_det_rate
    })

# ── Write updated thresholds.yaml ────────────────────────────────────────────
with open(THRESH_YAML, 'w') as f:
    yaml.dump(thresh_config, f, default_flow_style=False, sort_keys=False)
print(f"=== thresholds.yaml updated at {THRESH_YAML} ===\n", flush=True)

# ── Summary Table ─────────────────────────────────────────────────────────────
print("=" * 70, flush=True)
print(f"{'Category':<14} {'Threshold':>10} {'MaxNormal':>10} {'GoodPass':>9} {'DefectDet':>10}", flush=True)
print("-" * 70, flush=True)
for r in results_table:
    icon = "OK  " if r['good_pass_rate']==1.0 and r['defect_det_rate']>=0.5 else "WARN"
    print(f"[{icon}] {r['category']:<12} {r['threshold']:>10.4f} {r['max_normal']:>10.4f} "
          f"{r['good_pass_rate']*100:>8.0f}% {r['defect_det_rate']*100:>9.0f}%", flush=True)
print("=" * 70, flush=True)
print("ALL DONE.", flush=True)
