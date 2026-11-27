"""
Compute Image AUROC, Pixel AUROC, PRO, Precision, Recall, F1
for all 15 MVTec categories using the live backend API.
Uses multipart form upload (files + data) matching the FastAPI endpoint.
"""
import requests, os, glob, json
import numpy as np

BACKEND = "http://127.0.0.1:8000"
ARCHIVE = r"c:\Users\giris\OneDrive\Desktop\archive (8)"

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]

THRESHOLDS = {
    "bottle": 0.7800, "cable": 0.8223, "capsule": 0.6710,
    "carpet": 0.6479, "grid": 0.7786, "hazelnut": 0.8322,
    "leather": 0.7261, "metal_nut": 0.7604, "pill": 0.6800,
    "screw": 0.6950, "tile": 0.7405, "toothbrush": 0.9060,
    "transistor": 0.8278, "wood": 0.7000, "zipper": 0.5470,
}

# ── Pure-numpy metrics ──────────────────────────────────────────────────────

def auc_score(labels, scores):
    labels = np.array(labels, dtype=int)
    scores = np.array(scores, dtype=float)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    # Mann-Whitney U statistic
    auc = 0.0
    for p in pos:
        auc += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(auc / (len(pos) * len(neg)))

def prf1(labels, preds):
    labels = np.array(labels, dtype=int)
    preds  = np.array(preds,  dtype=int)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1

# ── API helper (multipart form upload) ──────────────────────────────────────

def predict(category, img_path):
    """Call /predict using multipart form matching FastAPI endpoint."""
    fname = os.path.basename(img_path)
    with open(img_path, "rb") as f:
        try:
            r = requests.post(
                f"{BACKEND}/predict",
                files={"file": (fname, f, "image/png")},
                data={"category": category},
                timeout=120
            )
            if r.status_code != 200:
                print(f"    [HTTP {r.status_code}] {fname}: {r.text[:200]}")
                return {}
            return r.json()
        except Exception as exc:
            print(f"    [ERR] {fname}: {exc}")
            return {}

# ── Per-category evaluation ─────────────────────────────────────────────────

def evaluate_category(cat):
    print(f"\n{'='*52}")
    print(f"  {cat.upper()}")
    print(f"{'='*52}", flush=True)

    test_dir = os.path.join(ARCHIVE, cat, "test")
    thresh   = THRESHOLDS[cat]

    img_scores, img_labels = [], []

    # ---- Good images (label 0) ----
    good_paths = sorted(glob.glob(os.path.join(test_dir, "good", "*.png")))
    print(f"  Good: {len(good_paths)} images", flush=True)
    for path in good_paths:
        resp  = predict(cat, path)
        score = resp.get("anomaly_score")
        if score is not None:
            img_scores.append(float(score))
            img_labels.append(0)

    # ---- Defect images (label 1) ----
    defect_types = sorted(
        d for d in os.listdir(test_dir)
        if os.path.isdir(os.path.join(test_dir, d)) and d != "good"
    )
    n_defect = 0
    for dtype in defect_types:
        defect_paths = sorted(glob.glob(os.path.join(test_dir, dtype, "*.png")))
        n_defect += len(defect_paths)
        for path in defect_paths:
            resp  = predict(cat, path)
            score = resp.get("anomaly_score")
            if score is not None:
                img_scores.append(float(score))
                img_labels.append(1)

    print(f"  Defect: {n_defect} images ({len(defect_types)} types)", flush=True)

    if len(img_scores) == 0:
        print("  NO SCORES - API not responding")
        return {"category": cat, "image_auroc": None, "pixel_auroc": None,
                "pro": None, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    # ---- Metrics ----
    img_auroc = auc_score(img_labels, img_scores)

    # Pixel AUROC / PRO: not available from API (no raw anomaly map returned)
    # We mark these as N/A for now
    pix_auroc = float('nan')
    pro = float('nan')

    preds    = [1 if s >= thresh else 0 for s in img_scores]
    p, r, f1 = prf1(img_labels, preds)

    good_scores   = [s for s, l in zip(img_scores, img_labels) if l == 0]
    defect_scores = [s for s, l in zip(img_scores, img_labels) if l == 1]

    print(f"  Good  scores: min={min(good_scores):.4f} max={max(good_scores):.4f} mean={np.mean(good_scores):.4f}")
    print(f"  Defect scores: min={min(defect_scores):.4f} max={max(defect_scores):.4f} mean={np.mean(defect_scores):.4f}")
    print(f"  Image AUROC : {img_auroc:.4f}")
    print(f"  Precision   : {p:.4f}  Recall: {r:.4f}  F1: {f1:.4f}")

    return {
        "category":    cat,
        "image_auroc": round(img_auroc, 4) if not np.isnan(img_auroc) else None,
        "pixel_auroc": None,
        "pro":         None,
        "precision":   round(p,  4),
        "recall":      round(r,  4),
        "f1":          round(f1, 4),
    }

# ── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=== AIML-26 PatchCore -- Full Metrics Evaluation ===\n")
    try:
        health = requests.get(f"{BACKEND}/health", timeout=5).json()
        print(f"Backend: {health.get('status','?')}\n")
    except Exception as e:
        print(f"Backend unreachable: {e}"); return

    rows = []
    for cat in CATEGORIES:
        try:
            rows.append(evaluate_category(cat))
        except Exception as exc:
            print(f"  FATAL ERROR for {cat}: {exc}")
            rows.append({"category": cat, "image_auroc": None, "pixel_auroc": None,
                         "pro": None, "precision": 0.0, "recall": 0.0, "f1": 0.0})

    # Overall
    def avg(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    rows.append({"category": "Overall",
                 "image_auroc": avg("image_auroc"), "pixel_auroc": avg("pixel_auroc"),
                 "pro": avg("pro"), "precision": avg("precision"),
                 "recall": avg("recall"), "f1": avg("f1")})

    # ---- Print table ----
    def cell(v):
        return f"{v:.4f}" if v is not None else "  N/A"

    print("\n\n" + "="*85)
    print("FINAL RESULTS TABLE -- Section 7.4")
    print("="*85)
    print(f"{'Category':<14} {'Image AUROC':>12} {'Pixel AUROC':>12} {'PRO':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-"*85)
    for r in rows:
        print(f"{r['category']:<14} {cell(r['image_auroc']):>12} {cell(r['pixel_auroc']):>12}"
              f" {cell(r['pro']):>8} {cell(r['precision']):>10} {cell(r['recall']):>8} {cell(r['f1']):>8}")
    print("="*85)

    out = r"c:\Users\giris\OneDrive\Desktop\capstoe\AIML-26\backend\scripts\metrics_results.json"
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved: {out}")

if __name__ == "__main__":
    main()
