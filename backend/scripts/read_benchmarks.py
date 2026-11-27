import json, glob, os

files = glob.glob(r'C:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\config\categories\*.json')
for f in sorted(files):
    name = os.path.basename(f).replace('.json', '')
    with open(f) as fp:
        d = json.load(fp)
        bm = d.get('benchmark_metrics', {})
        print(f"{name:12s} | {bm.get('image_auroc')} | {bm.get('pixel_auroc')} | {bm.get('pixel_f1')}")
