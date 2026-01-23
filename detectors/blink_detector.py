from collections import deque
import cv2
import mediapipe as mp
import numpy as np
import time

class BlinkDetector:
    def __init__(self, ear_threshold=0.21, consec_frames=2, smoothing_window=5):
        """
        Initialize BlinkDetector with MediaPipe FaceMesh.
        
        Args:
            ear_threshold (float): Eye Aspect Ratio threshold to indicate closed eye.
            consec_frames (int): Number of consecutive frames the eye must be closed to count as a blink.
            smoothing_window (int): Number of frames to use for EAR smoothing.
        """
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self.smoothing_window = smoothing_window
        
        # Initialize MediaPipe FaceMesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # State variables
        self.blink_count = 0
        self.frame_counter = 0
        self.blink_score = 0
        self.start_time = time.time()
        self.last_blink_time = time.time()
        
        # Smoothing buffers
        self.ear_history = deque(maxlen=smoothing_window)
        
        # Landmark indices for eyes (Right and Left - straight from MediaPipe)
        # These are specific to the 468-point model
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def _calculate_ear(self, landmarks, indices):
        """
        Calculate Eye Aspect Ratio (EAR) for a single eye.
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        """
        # Retrieve landmarks for the eye
        # indices: p1, p2, p3, p4, p5, p6
        # vertical 1: p2-p6 (indices[1] - indices[5])
        # vertical 2: p3-p5 (indices[2] - indices[4])
        # horizontal: p1-p4 (indices[0] - indices[3])
        
        # Helper to get numpy point
        def get_point(idx):
            return np.array([landmarks[idx].x, landmarks[idx].y])

        p1 = get_point(indices[0])
        p2 = get_point(indices[1])
        p3 = get_point(indices[2])
        p4 = get_point(indices[3])
        p5 = get_point(indices[4])
        p6 = get_point(indices[5])
        
        # Calculate distances
        v1 = np.linalg.norm(p2 - p6)
        v2 = np.linalg.norm(p3 - p5)
        h = np.linalg.norm(p1 - p4)
        
        ear = (v1 + v2) / (2.0 * h) if h > 0 else 0.0
        return ear

    def process_frame(self, face_crop):
        """
        Process the face crop to detect blinks and calculate score.
        
        Args:
            face_crop (numpy.ndarray): Cropped face image (BGR).
            
        Returns:
            dict: {
                "blink_score": int (0-30),
                "blink_status": str ("NORMAL" or "SUSPICIOUS"),
                "ear_value": float (smoothed ear),
                "raw_ear": float (instantaneous ear)
            }
        """
        if face_crop is None or face_crop.size == 0:
            return {
                "blink_score": 0,
                "blink_status": "NO FACE",
                "ear_value": 0.0,
                "raw_ear": 0.0
            }

        # MediaPipe requires RGB
        rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        
        results = self.face_mesh.process(rgb_face)
        
        current_ear = 0.0
        smoothed_ear = 0.0
        
        if results.multi_face_landmarks:
            # We assume the crop contains the primary face
            landmarks = results.multi_face_landmarks[0].landmark
            
            # Calculate EAR for both eyes
            left_ear = self._calculate_ear(landmarks, self.LEFT_EYE)
            right_ear = self._calculate_ear(landmarks, self.RIGHT_EYE)
            
            current_ear = (left_ear + right_ear) / 2.0
            
            # Add to history and smooth
            self.ear_history.append(current_ear)
            smoothed_ear = sum(self.ear_history) / len(self.ear_history)
            
            # Blink Detection Logic
            if smoothed_ear < self.ear_threshold:
                self.frame_counter += 1
            else:
                # If eyes were closed for sufficient number of frames, count as blink
                if self.frame_counter >= self.consec_frames:
                    self.blink_count += 1
                    self.last_blink_time = time.time()
                
                self.frame_counter = 0
                
        # Scoring Logic (Deepfake Detection)
        # Logic: Deepfakes often don't blink or blink irregularly.
        # We will use "Time Since Last Blink" as a heuristic for now.
        # If time since last blink > 10 seconds -> Suspicious
        
        time_since_last_blink = time.time() - self.last_blink_time
        
        # Simple mapping: 
        # 0-5s: Normal (Score 0)
        # 5-10s: Warning (Score increases)
        # >10s: Suspicious (Score high)
        
        if time_since_last_blink < 5:
            self.blink_score = 0
            status = "NORMAL"
        elif time_since_last_blink < 10:
            # Scale 0 to 15
            self.blink_score = int((time_since_last_blink - 5) * 3)
            status = "NORMAL"
        else:
            # Scale 15 to 30
            # Cap at 30
            self.blink_score = 15 + int((time_since_last_blink - 10) * 3)
            self.blink_score = min(30, self.blink_score)
            status = "SUSPICIOUS"
            
        # Also, check for "Too Frequent" blinking if needed? 
        # For now, focus on Lack of Blinking (common in Deepfakes)
        
        return {
            "blink_score": self.blink_score,
            "blink_status": status,
            "ear_value": smoothed_ear,
            "raw_ear": current_ear,
            "blink_count": self.blink_count
        }
