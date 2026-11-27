"""
fix_category_jsons.py
Syncs all 15 category JSON configs from thresholds.yaml
so image_threshold, pixel_threshold, threshold_method are all consistent.
"""
import json, os, yaml
from pathlib import Path

cats_dir   = Path(r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\config\categories')
thresh_yml = Path(r'c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\configs\thresholds.yaml')

with open(thresh_yml) as f:
    thresh = yaml.safe_load(f)

for jf in sorted(cats_dir.glob('*.json')):
    cat = jf.stem
    with open(jf) as f:
        cfg = json.load(f)

    ycat = thresh.get('categories', {}).get(cat, {})

    if 'image_threshold' in ycat:
        cfg['image_threshold'] = float(ycat['image_threshold'])
    if 'pixel_threshold' in ycat:
        cfg['pixel_threshold']         = int(ycat['pixel_threshold'])
        cfg['optimal_pixel_threshold'] = int(ycat['pixel_threshold'])
    # Use fixed thresholding for all — pixel_threshold from yaml is calibrated
    cfg['threshold_method'] = 'fixed'
    cfg['min_box_area']     = int(ycat.get('min_box_area', 500 if cat == 'bottle' else 100))

    with open(jf, 'w') as f:
        json.dump(cfg, f, indent=2)
    print(f'  [{cat:12s}]  image_threshold={cfg["image_threshold"]:.4f}  pixel_threshold={cfg["pixel_threshold"]}')

print('All 15 category JSON files synced.')
