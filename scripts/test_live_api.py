import requests
import json

url = "http://localhost:8000/predict"

# 1. Test normal bottle 059.png
good_path = r"c:\Users\giris\OneDrive\Desktop\archive (8)\bottle\train\good\059.png"
with open(good_path, "rb") as f:
    files = {"file": ("059.png", f, "image/png")}
    data = {"category": "bottle"}
    resp = requests.post(url, files=files, data=data)

print("Status Code (good):", resp.status_code)
res = resp.json()
print("=== NORMAL BOTTLE (059.png) ===")
print("  Prediction:             ", res.get("prediction"))
print("  Anomaly Score:          ", res.get("anomaly_score"))
print("  Decision Threshold:     ", res.get("image_threshold"))
print("  Localization Threshold: ", res.get("localization_threshold"), "/", res.get("threshold_scale"))
print("  Bounding Boxes:         ", len(res.get("bounding_boxes", [])))
print("  Latency:                ", res.get("processing_time_ms"), "ms")
if "debug" in res and res["debug"]:
    dbg = res["debug"]
    print("  Debug Foreground Ratio: ", dbg.get("binary_mask_foreground_ratio"))
    print("  Debug Box Count (pre):  ", dbg.get("component_count_before_filter"))
    print("  Debug Box Count (post): ", dbg.get("component_count_after_filter"))

# 2. Test defective bottle broken_large/000.png
def_path = r"c:\Users\giris\OneDrive\Desktop\archive (8)\bottle\test\broken_large\000.png"
with open(def_path, "rb") as f:
    files = {"file": ("000.png", f, "image/png")}
    data = {"category": "bottle"}
    resp2 = requests.post(url, files=files, data=data)

print("\nStatus Code (defect):", resp2.status_code)
res2 = resp2.json()
print("=== DEFECTIVE BOTTLE (broken_large/000.png) ===")
print("  Prediction:             ", res2.get("prediction"))
print("  Anomaly Score:          ", res2.get("anomaly_score"))
print("  Decision Threshold:     ", res2.get("image_threshold"))
print("  Localization Threshold: ", res2.get("localization_threshold"), "/", res2.get("threshold_scale"))
print("  Bounding Boxes:         ", len(res2.get("bounding_boxes", [])))
print("  Latency:                ", res2.get("processing_time_ms"), "ms")
if "bounding_boxes" in res2:
    for i, b in enumerate(res2["bounding_boxes"]):
        print(f"    Box #{i+1}: [{b['x']}, {b['y']}, {b['width']}, {b['height']}], area={b['area']}")
