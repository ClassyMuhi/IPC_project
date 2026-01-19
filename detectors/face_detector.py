import cv2
import numpy as np
from ultralytics import YOLO
import os

class FaceDetector:
    def __init__(self, model_path='models/yolov8n-face.pt', conf_threshold=0.5):
        """
        Initialize the FaceDetector with YOLOv8 model.
        
        Args:
            model_path (str): Path to the YOLOv8 face model file.
            conf_threshold (float): Confidence threshold for detections.
        """
        self.conf_threshold = conf_threshold
        
        # Check if model exists
        if not os.path.exists(model_path):
            # Fallback to standard yolov8n.pt if face model not found (for demo purposes)
            # In production, this should likely raise an error or download the specific face model
            print(f"Warning: Model not found at {model_path}. Please ensure 'yolov8n-face.pt' is in the models directory.")
            print("Attempting to load standard 'yolov8n.pt' which might detect 'person' class instead of faces specifically, or fail if not configured for faces.")
            # For this specific member task, we will try to load it anyway so the code structure works
            # but user effectively needs the correct model.
        
        try:
            self.model = YOLO(model_path)
            # Warmup
            self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
            print(f"FaceDetector loaded successfully with model: {model_path}")
        except Exception as e:
            print(f"Error loading face model {model_path}: {e}")
            print("FALLBACK: Loading standard 'yolov8n.pt' (Object Detection).")
            print("NOTE: This will detect 'person' class. Performance on 'face only' might be different.")
            try:
                self.model = YOLO('yolov8n.pt')
                self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
                print("Fallback model loaded successfully.")
            except Exception as e2:
                print(f"Critical error loading fallback model: {e2}")
                raise

    def detect_faces(self, frame):
        """
        Detect faces in the frame.
        
        Args:
            frame (numpy.ndarray): Input image frame (BGR).
            
        Returns:
            list: List of bounding boxes [(x1, y1, x2, y2), ...]
        """
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        
        boxes = []
        if results and len(results) > 0:
            for box in results[0].boxes:
                # box.xyxy is [x1, y1, x2, y2]
                coords = box.xyxy[0].cpu().numpy().astype(int)
                boxes.append(tuple(coords))
        
        return boxes

    def _select_primary_face(self, boxes, frame_center):
        """
        Select the primary face (largest area and closest to center).
        
        Args:
            boxes (list): List of bounding boxes.
            frame_center (tuple): (cx, cy) of the frame.
            
        Returns:
            tuple: Selected bounding box (x1, y1, x2, y2) or None.
        """
        if not boxes:
            return None
            
        # Strategy: Prioritize largest face. If roughly same size, pick center-most.
        # For this implementation, we will strictly pick the largest area as per common deepfake scenarios.
        
        best_box = None
        max_area = 0
        
        for box in boxes:
            x1, y1, x2, y2 = box
            w = x2 - x1
            h = y2 - y1
            area = w * h
            
            if area > max_area:
                max_area = area
                best_box = box
                
        return best_box

    def _crop_with_padding(self, frame, box, padding_pct=0.2):
        """
        Crop the face with some safe padding.
        
        Args:
            frame (numpy.ndarray): Source frame.
            box (tuple): (x1, y1, x2, y2)
            padding_pct (float): Percentage of padding to add.
            
        Returns:
            numpy.ndarray: Cropped face image.
            tuple: The adjusted bounding box used for the crop (x1, y1, x2, y2).
        """
        if box is None:
            return None, None
            
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = box
        w_box = x2 - x1
        h_box = y2 - y1
        
        # Calculate padding
        pad_w = int(w_box * padding_pct)
        pad_h = int(h_box * padding_pct)
        
        # Apply padding and clip to image boundaries
        nx1 = max(0, x1 - pad_w)
        ny1 = max(0, y1 - pad_h)
        nx2 = min(w_img, x2 + pad_w)
        ny2 = min(h_img, y2 + pad_h)
        
        # Crop
        face_crop = frame[ny1:ny2, nx1:nx2]
        
        return face_crop, (nx1, ny1, nx2, ny2)

    def get_face_crop(self, frame):
        """
        Main pipeline method.
        1. Detect faces
        2. Select primary face
        3. Crop with padding
        
        Returns:
            dict: Strict output format {"face_crop": img, "face_bbox": (x1, y1, x2, y2)}
                  Returns None for values if no face detected.
        """
        if frame is None:
            return {"face_crop": None, "face_bbox": None}
            
        boxes = self.detect_faces(frame)
        
        h, w = frame.shape[:2]
        center = (w // 2, h // 2)
        
        primary_box = self._select_primary_face(boxes, center)
        
        if primary_box is None:
             return {
                "face_crop": None,
                "face_bbox": None
            }
            
        face_img, final_bbox = self._crop_with_padding(frame, primary_box)
        
        return {
            "face_crop": face_img,
            "face_bbox": final_bbox
        }

# Simple usage example block for testing when running this file directly
if __name__ == "__main__":
    print("Testing FaceDetector module...")
    # This assumes you have a webcam connected or a video file
    try:
        detector = FaceDetector(model_path='../models/yolov8n-face.pt') 
        # Note: path is relative to where you run it usually, adjusting for this test block
        # If running from deepfake_detection_yolo root: 'models/yolov8n-face.pt'
    except:
        print("Could not initialize detector (likely missing model).")
