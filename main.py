import sys
import os
import site

# Ensure user site packages are in path (fixes ModuleNotFoundError in some envs)
try:
    user_site = site.getusersitepackages()
    if user_site not in sys.path:
        sys.path.append(user_site)
except Exception:
    pass

import cv2
import time

# Import detectors after path fix
try:
    from detectors.face_detector import FaceDetector
    from detectors.blink_detector import BlinkDetector
except ImportError as e:
    print(f"CRITICAL ERROR: Failed to import modules: {e}")
    print("Please run: pip install -r requirements.txt")
    print("Or: pip install mediapipe opencv-python ultralytics")
    sys.exit(1)

def main():
    print("Initializing Deepfake Detection System...")
    
    # --- MEMBER 1: Face Detector ---
    try:
        face_detector = FaceDetector(model_path='models/yolov8n-face.pt', conf_threshold=0.5)
    except Exception as e:
        print(f"Failed to load FaceDetector: {e}")
        return

    # --- MEMBER 2: Blink Detector ---
    try:
        blink_detector = BlinkDetector()
        print("BlinkDetector loaded successfully.")
    except Exception as e:
        print(f"Failed to load BlinkDetector: {e}")
        return

    # Open Webcam
    cap = None
    # Try indices with DirectShow backend (often more stable on Windows)
    for index in [0, 1]:
        print(f"Attempting to open webcam at index {index} with CAP_DSHOW...")
        # cv2.CAP_DSHOW is recommended for Windows
        temp_cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        
        if temp_cap.isOpened():
            # Set resolution immediately (optional, sometimes helps stability to set before first read)
            temp_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            temp_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            # Try to read a frame to ensure it really works
            ret, _ = temp_cap.read()
            if ret:
                cap = temp_cap
                print(f"Successfully opened webcam at index {index}")
                break
            else:
                print(f"Webcam at index {index} opened but failed to read frame.")
                temp_cap.release()
        else:
            print(f"Could not open webcam at index {index}")
            
    if cap is None:
        print("Error: Could not open any webcam. Please check your camera connection.")
        return

    print("Starting video loop. Press 'q' to exit.")
    
    prev_time = time.time()
    
    while True:
        # Robust read
        try:
            ret, frame = cap.read()
        except cv2.error as e:
            print(f"OpenCV error reading frame: {e}")
            ret = False

        if not ret:
            print("Failed to capture frame.")
            # Verify if camera is still open
            if not cap.isOpened():
                print("Camera disconnected.")
                break
            continue

        # --- MEMBER 1 TASK: DETECTION & CROP ---
        face_result = face_detector.get_face_crop(frame)
        face_crop = face_result["face_crop"]
        bbox = face_result["face_bbox"]
        
        # --- MEMBER 2 TASK: BLINK DETECTION ---
        blink_data = {
            "blink_score": 0,
            "blink_status": "WAITING",
            "ear_value": 0.0,
            "blink_count": 0
        }
        
        if face_crop is not None:
            # Pass crop to Blink Detector
            blink_data = blink_detector.process_frame(face_crop)
            
        # ---------------------------------------

        # Visualization
        if bbox:
            x1, y1, x2, y2 = bbox
            # Draw bounding box on main frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Primary Face", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Display Blink Stats near the box
            status_color = (0, 255, 0) if blink_data["blink_status"] == "NORMAL" else (0, 0, 255)
            
            info_text = f"Blinks: {blink_data['blink_count']} | Score: {blink_data['blink_score']}"
            cv2.putText(frame, info_text, (x1, y2 + 25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.putText(frame, f"Status: {blink_data['blink_status']}", (x1, y2 + 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            
        else:
            cv2.putText(frame, "No Face Detected", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # FPS Calculation
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        
        # Display EAR on screen for debugging
        cv2.putText(frame, f"EAR: {blink_data['ear_value']:.2f}", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        # Show Raw EAR for comparison
        if "raw_ear" in blink_data:
            cv2.putText(frame, f"Raw: {blink_data['raw_ear']:.2f}", (10, 85), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

        cv2.imshow("Deepfake Detection System - Member 1 & 2 Integrated", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
    