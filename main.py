import sys
import os
import site
import cv2
import time

# Ensure user site packages are in path
try:
    user_site = site.getusersitepackages()
    if user_site not in sys.path:
        sys.path.append(user_site)
except Exception:
    pass

# Import detectors
try:
    from detectors.face_detector import FaceDetector
    from detectors.blink_detector import BlinkDetector
    from detectors.texture_detector import TextureDetector
    from core.fusion_engine import FusionEngine
    from ui.ui_overlay import UIOverlay
except ImportError as e:
    print(f"CRITICAL ERROR: Failed to import modules: {e}")
    print("Please run: pip install -r requirements.txt")
    sys.exit(1)

def main():
    print("Initializing Deepfake Detection System...")
    
    # --- Initialize Modules ---
    try:
        face_detector = FaceDetector(model_path='models/yolov8n-face.pt', conf_threshold=0.5)
        blink_detector = BlinkDetector()
        texture_detector = TextureDetector()
        fusion_engine = FusionEngine()
        ui_overlay = UIOverlay()
        print("All modules loaded successfully.")
    except Exception as e:
        print(f"Failed to load modules: {e}")
        return

    # Open Webcam
    cap = None
    for index in [0, 1]:
        print(f"Attempting to open webcam at index {index}...")
        temp_cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        
        if temp_cap.isOpened():
            temp_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            temp_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ret, _ = temp_cap.read()
            if ret:
                cap = temp_cap
                break
            else:
                temp_cap.release()
            
    if cap is None:
        print("Error: Could not open any webcam.")
        return

    print("Starting video loop. Press 'q' to exit.")
    
    prev_time = time.time()
    
    while True:
        try:
            ret, frame = cap.read()
            if not ret: break
        except Exception:
            break

        # --- 1. Face Detection ---
        face_result = face_detector.get_face_crop(frame)
        face_crop = face_result["face_crop"]
        bbox = face_result["face_bbox"]
        
        # --- 2. Module Analysis ---
        blink_score = 0.0
        texture_score = 0.0
        lipsync_score = 0.0 # Placeholder for now
        
        # Blink Detector
        if face_crop is not None:
            blink_data = blink_detector.process_frame(face_crop)
            # Normalize Blink Score (0-30 -> 0-1)
            blink_score = min(1.0, blink_data["blink_score"] / 30.0)
            
            # Texture Detector
            texture_score, texture_var = texture_detector.process_frame(face_crop)
            
            # LipSync (Placeholder: 0.0 = Real, matching 'safe' default)
            lipsync_score = 0.0 
            
        # --- 3. Fusion Engine ---
        fusion_result = fusion_engine.fuse_scores(blink_score, lipsync_score, texture_score)
        
        # Inject raw variance into breakdown for UI debugging
        if face_crop is not None:
             fusion_result["breakdown"]["texture_var"] = round(texture_var, 1)
        else:
             fusion_result["breakdown"]["texture_var"] = 0.0
        
        # --- 4. UI Overlay ---
        # Pass breakdown with normalized scores
        # Note: blink_detector returns status, but ui_overlay uses scores from fusion_result
        
        frame = ui_overlay.draw_overlay(frame, bbox, fusion_result)

        # --- FPS ---
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Deepfake Detection System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
    