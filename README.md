# Deepfake Detection System - Member 1 (Face Detection)

This component handles the real-time face detection pipeline using YOLOv8.

## Project Structure
- `detectors/face_detector.py`: Main Member 1 module.
- `main.py`: Demo script to run the webcam and verify detection.
- `models/`: Directory for YOLO models.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Get the Model**:
   - Download `yolov8n-face.pt` and place it in the `models/` directory.
   - If you cannot find the specific face model, you can download the standard `yolov8n.pt` from Ultralytics, but performance/accuracy for "faces only" might vary (it detects many objects).
   - Link: [YOLOv8-Face on GitHub](https://github.com/derronqi/yolov8-face) or [Ultralytics](https://github.com/ultralytics/ultralytics) (export/train for face if needed).
   
## Usage

Run the verification script:
```bash
python main.py
```

## Member 1 Deliverable
The `FaceDetector` class in `detectors/face_detector.py` provides:
- `get_face_crop(frame)`: Returns `{"face_crop": img, "face_bbox": (x1, y1, x2, y2)}`.
- Handles real-time video input.
- Selects the largest face as the primary subject.
