import requests
import os

def download_file(url, target_path):
    print(f"Attempting to download from {url}...")
    try:
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(target_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Success! Downloaded to {target_path}")
            return True
        else:
            print(f"Failed with status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"Error: {e}")
        return False

urls = [
    "https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov8n-face.pt",
    "https://huggingface.co/Bingsu/yolov8-face/resolve/main/yolov8n-face.pt",
    "https://github.com/derronqi/yolov8-face/releases/download/v1.0.0/yolov8n-face.pt"
]

target = "models/yolov8n-face.pt"
if not os.path.exists("models"):
    os.makedirs("models")

for url in urls:
    if download_file(url, target):
        break
else:
    print("Could not download model from any source.")
