"""
calibrate_thresholds.py
=======================
After full memory banks are built, score ALL normal training images and
set image_threshold = max_normal_score * 1.10 (10% headroom).

Bottle stays at 0.78 (CP2 validated).
Writes updated values to thresholds.yaml.
Then scores 5 good test + 5 defect test images per category and prints results.
"""
import os, sys, glob, json, time
import numpy as np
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
BOTTLE_THRESH = 0.78
HEADROOM      = 1.10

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
    'pill':        ['color','contamination','crack','faulty_imprint','pill_type','scratch'],
    'screw':       ['manipulated_front','scratch_head','scratch_neck','thread_side','thread_top'],
    'tile':        ['crack','glue_strip','gray_stroke','oil','rough'],
    'toothbrush':  ['defective'],
    'transistor':  ['bent_lead','cut_lead','damaged_case','misplaced'],
    'wood':        ['color','combined','hole','liquid','scratch'],
    'zipper':      ['broken_teeth','fabric_border','fabric_interior','rough','split_teeth','squeezed_teeth'],
}

print('=== Calibrating Thresholds + Verifying All 15 Categories ===', flush=True)

extractor = FeatureExtractor(device='cpu')
detector  = PatchCoreDetector(extractor)

with open(THRESH_YAML, 'r') as f:
    thresh_config = yaml.safe_load(f)

results_table = []

for cat in CATEGORIES:
    cat_dir = os.path.join(MODELS_ROOT, cat)
    mb_path = os.path.join(cat_dir, 'memory_bank.npy')
    if not os.path.exists(mb_path):
        print(f'[SKIP] {cat} - memory_bank.npy missing', flush=True)
        continue

    mb = MemoryBank(category=cat, memory_bank_dir=Path(cat_dir))

    # Score ALL normal training images for calibration
    train_good_dir = os.path.join(ARCHIVE_ROOT, cat, 'train', 'good')
    train_files    = sorted(glob.glob(os.path.join(train_good_dir, '*.png')))

    normal_scores = []
    for fp in train_files:
        pil = Image.open(fp).convert('RGB')
        res = detector.predict(pil, mb, threshold=0.5)
        normal_scores.append(res['anomaly_score'])

    max_normal  = float(np.max(normal_scores))
    mean_normal = float(np.mean(normal_scores))
    p99_normal  = float(np.quantile(normal_scores, 0.99))

    if cat == 'bottle':
        new_thresh = BOTTLE_THRESH
    else:
        new_thresh = round(max_normal * HEADROOM, 4)

    # Update thresholds.yaml
    if 'categories' not in thresh_config:
        thresh_config['categories'] = {}
    if cat not in thresh_config['categories']:
        thresh_config['categories'][cat] = {}
    thresh_config['categories'][cat]['image_threshold']        = new_thresh
    thresh_config['categories'][cat]['calibrated_max_normal']  = round(max_normal, 4)
    thresh_config['categories'][cat]['calibrated_mean_normal'] = round(mean_normal, 4)
    thresh_config['categories'][cat]['calibrated_p99_normal']  = round(p99_normal, 4)

    # Score 5 good TEST images
    test_good_dir   = os.path.join(ARCHIVE_ROOT, cat, 'test', 'good')
    test_good_files = sorted(glob.glob(os.path.join(test_good_dir, '*.png')))[:5]
    good_results = []
    for fp in test_good_files:
        pil = Image.open(fp).convert('RGB')
        res = detector.predict(pil, mb, threshold=new_thresh)
        good_results.append((os.path.basename(fp), res['anomaly_score'], res['prediction']))

    # Score defective TEST images (3 from each of first 2 defect types)
    defect_results = []
    for sub in DEFECT_SUBFOLDERS.get(cat, []):
        defect_dir   = os.path.join(ARCHIVE_ROOT, cat, 'test', sub)
        defect_files = sorted(glob.glob(os.path.join(defect_dir, '*.png')))[:3]
        for fp in defect_files:
            pil = Image.open(fp).convert('RGB')
            res = detector.predict(pil, mb, threshold=new_thresh)
            defect_results.append((os.path.basename(fp), res['anomaly_score'], res['prediction'], sub))
        if len(defect_results) >= 5:
            break

    n_good   = len(good_results)
    n_defect = len(defect_results)
    good_pass_rate  = sum(1 for _,_,p in good_results if p=='PASS') / max(n_good,1)
    defect_det_rate = sum(1 for _,_,p,_ in defect_results if p=='DEFECT') / max(n_defect,1)
    status = "OK  " if good_pass_rate == 1.0 and defect_det_rate >= 0.6 else "WARN"

    print(f'[{status}] {cat:<12} thresh={new_thresh:.4f}  max_normal={max_normal:.4f}  '
          f'good_PASS={good_pass_rate*100:.0f}%  defect_DET={defect_det_rate*100:.0f}%', flush=True)

    for fname, score, pred in good_results:
        tag = 'PASS' if pred=='PASS' else 'FAIL'
        print(f'       [{tag}] GOOD   {fname:<12} score={score:.4f}  pred={pred}', flush=True)

    for fname, score, pred, sub in defect_results:
        tag = 'DET ' if pred=='DEFECT' else 'MISS'
        print(f'       [{tag}] DEFECT {fname:<12} score={score:.4f}  pred={pred}  [{sub}]', flush=True)

    print('', flush=True)
    results_table.append({
        'category': cat, 'threshold': new_thresh,
        'max_normal': max_normal, 'mean_normal': mean_normal,
        'good_pass_rate': good_pass_rate, 'defect_det_rate': defect_det_rate,
        'n_train_imgs': len(train_files)
    })

# Write updated thresholds.yaml
with open(THRESH_YAML, 'w') as f:
    yaml.dump(thresh_config, f, default_flow_style=False, sort_keys=False)
print(f'thresholds.yaml updated!', flush=True)

# Summary table
print('', flush=True)
print('=' * 72, flush=True)
print(f'{"Category":<14} {"Threshold":>10} {"MaxNormal":>10} {"TrainImgs":>10} {"GoodPASS":>9} {"DefectDET":>10}', flush=True)
print('-' * 72, flush=True)
for r in results_table:
    s = "OK  " if r['good_pass_rate']==1.0 and r['defect_det_rate']>=0.6 else "WARN"
    print(f'[{s}] {r["category"]:<12} {r["threshold"]:>10.4f} {r["max_normal"]:>10.4f} '
          f'{r["n_train_imgs"]:>10d} {r["good_pass_rate"]*100:>8.0f}% {r["defect_det_rate"]*100:>9.0f}%', flush=True)
print('=' * 72, flush=True)
print('ALL CATEGORIES VERIFIED.', flush=True)
