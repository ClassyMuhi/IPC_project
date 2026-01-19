import cv2
import time
from detectors.face_detector import FaceDetector

def main():
    print("Initializing Face Detector (Member 1 Pipeline)...")
    
    # Initialize Detector
    # Ensure you have the model 'yolov8n-face.pt' in the models/ folder.
    # If not, you can try standard 'yolov8n.pt' for testing (detects persons, not just faces).
    try:
        detector = FaceDetector(model_path='models/yolov8n-face.pt', conf_threshold=0.5)
    except Exception as e:
        print(f"Failed to load detector: {e}")
        print("Please ensure you have 'yolov8n-face.pt' in the 'models' directory.")
        return

    # Open Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # 1280x720 is usually a good balance for quality and speed
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Starting video loop. Press 'q' to exit.")
    
    prev_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame.")
            break

        # --- MEMBER 1 TASK: DETECTION & CROP ---
        result = detector.get_face_crop(frame)
        
        face_crop = result["face_crop"]
        bbox = result["face_bbox"]
        # ---------------------------------------

        # Visualization
        if bbox:
            x1, y1, x2, y2 = bbox
            # Draw bounding box on main frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Primary Face", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show the crop in a separate window (optional verification)
            if face_crop is not None and face_crop.size > 0:
                cv2.imshow("Member 1 - Face Crop", face_crop)
        else:
            cv2.putText(frame, "No Face Detected", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # FPS Calculation
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Deepfake Detection System - Member 1 View", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
