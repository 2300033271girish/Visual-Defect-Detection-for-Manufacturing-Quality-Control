import requests, base64, glob, os

ARCHIVE = r"c:\Users\giris\OneDrive\Desktop\archive (8)"
BACKEND = "http://127.0.0.1:8000"

# Test just one bottle good image
img_path = glob.glob(os.path.join(ARCHIVE, "bottle", "test", "good", "*.png"))[0]
with open(img_path, "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

r = requests.post(f"{BACKEND}/predict",
                  json={"category": "bottle", "image_data": b64},
                  timeout=60)

print("Status:", r.status_code)
import json
resp = r.json()
print("Keys:", list(resp.keys()))
print("Full response (truncated):")
# Print all keys and their values (truncate long ones)
for k, v in resp.items():
    if isinstance(v, str) and len(v) > 100:
        print(f"  {k}: <{len(v)} chars>")
    else:
        print(f"  {k}: {v}")
