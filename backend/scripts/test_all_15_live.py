import requests, glob, os

url = 'http://127.0.0.1:8000/predict'
archive = r'c:\Users\giris\OneDrive\Desktop\archive (8)'

all_cats = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
    'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]

passed_count = 0
total_count = 0

print("=== EVALUATING ALL 15 CATEGORIES ON BACKEND ===")
for cat in all_cats:
    good_img = sorted(glob.glob(os.path.join(archive, cat, 'test', 'good', '*.png')))[0]
    with open(good_img, 'rb') as f:
        r_good = requests.post(url, files={'file': (os.path.basename(good_img), f, 'image/png')}, data={'category': cat}).json()
    
    def_sub = [d for d in os.listdir(os.path.join(archive, cat, 'test')) if d != 'good'][0]
    def_img = sorted(glob.glob(os.path.join(archive, cat, 'test', def_sub, '*.png')))[0]
    with open(def_img, 'rb') as f:
        r_def = requests.post(url, files={'file': (os.path.basename(def_img), f, 'image/png')}, data={'category': cat}).json()
        
    p_good = r_good.get('prediction')
    s_good = r_good.get('anomaly_score', 0.0)
    t_good = r_good.get('threshold', 0.0)
    
    p_def = r_def.get('prediction')
    s_def = r_def.get('anomaly_score', 0.0)
    
    good_ok = (p_good == 'PASS')
    def_ok = (p_def == 'DEFECT')
    
    status = "OK" if (good_ok and def_ok) else "CHECK"
    print(f"[{status:5s}] {cat:12s} | GOOD: {p_good} ({s_good:.4f}) | DEFECT: {p_def} ({s_def:.4f}) | Thresh: {t_good:.4f}")
    
    if good_ok: passed_count += 1
    if def_ok: passed_count += 1
    total_count += 2

print(f"\nTOTAL PASSED: {passed_count}/{total_count} ({passed_count/total_count*100:.1f}%)")
