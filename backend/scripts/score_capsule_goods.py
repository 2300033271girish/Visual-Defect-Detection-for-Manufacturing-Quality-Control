import requests, base64, os, glob

archive = r'c:\Users\giris\OneDrive\Desktop\archive (8)\capsule\test\good'

results = []
for img_path in sorted(glob.glob(archive + r'\*.png')):
    with open(img_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()
    r = requests.post('http://127.0.0.1:8000/predict',
                      json={'category': 'capsule', 'image_data': b64}, timeout=30)
    d = r.json()
    name = os.path.basename(img_path)
    score = d.get('anomaly_score', 0)
    pred = d.get('prediction', '?')
    results.append((name, score, pred))
    status = "OK" if pred == "PASS" else "FALSE-POSITIVE"
    print(f"[{status}] {name}: {score:.4f} -> {pred}")

goods = [s for _, s, _ in results]
print(f"\nTotal: {len(goods)} images")
print(f"Min:  {min(goods):.4f}")
print(f"Max:  {max(goods):.4f}")
print(f"Mean: {sum(goods)/len(goods):.4f}")
false_pos = sum(1 for _, _, p in results if p == 'DEFECT')
print(f"False positives: {false_pos}/{len(goods)}")
