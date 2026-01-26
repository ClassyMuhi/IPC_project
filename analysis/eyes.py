import numpy as np
import scipy.spatial.distance as dist

class EyeAnalysis:
    def __init__(self):
        # MediaPipe 468 Landmarks Indices
        # Left Eye
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        # Right Eye
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def calculate_ear(self, landmarks):
        """
        Computes the Eye Aspect Ratio (EAR) for both eyes.
        
        Args:
            landmarks: List of MediaPipe landmark objects (with .x, .y attributes).
            
        Returns:
            dict: {"left": float, "right": float, "avg": float}
        """
        left_ear = self._eye_aspect_ratio(landmarks, self.LEFT_EYE)
        right_ear = self._eye_aspect_ratio(landmarks, self.RIGHT_EYE)
        
        return {
            "left": left_ear,
            "right": right_ear,
            "avg": (left_ear + right_ear) / 2.0
        }

    def _eye_aspect_ratio(self, landmarks, eye_indices):
        # Extract coordinates
        # Vertical 1: p2 (1) - p6 (5)
        # Vertical 2: p3 (2) - p5 (4)
        # Horizontal: p1 (0) - p4 (3)
        
        def get_pt(idx):
            return np.array([landmarks[idx].x, landmarks[idx].y])

        p1 = get_pt(eye_indices[0])
        p2 = get_pt(eye_indices[1])
        p3 = get_pt(eye_indices[2])
        p4 = get_pt(eye_indices[3])
        p5 = get_pt(eye_indices[4])
        p6 = get_pt(eye_indices[5])

        # Vertical distances
        v1 = np.linalg.norm(p2 - p6)
        v2 = np.linalg.norm(p3 - p5)

        # Horizontal distance
        h = np.linalg.norm(p1 - p4)

        if h == 0: return 0.0
        ear = (v1 + v2) / (2.0 * h)
        return ear

    def detect_blinks(self, ear_signal, fps, threshold=0.21, min_duration=0.05):
        """
        Detects blinks from a TEMPORAL signal of EAR values.
        
        Args:
            ear_signal (list[float]): Time-series of EAR values.
            fps (float): Frames per second.
            threshold (float): EAR threshold for closing.
            min_duration (float): Minimum duration (seconds) to count as blink.
            
        Returns:
            dict: {
                "blink_count": int,
                "blink_rate": float (blinks/min),
                "blinks_indices": list of (start_idx, end_idx)
            }
        """
        ear_signal = np.array(ear_signal)
        n_frames = len(ear_signal)
        
        blink_frames = ear_signal < threshold
        
        blinks = []
        in_blink = False
        start_idx = 0
        
        for i, closed in enumerate(blink_frames):
            if closed and not in_blink:
                in_blink = True
                start_idx = i
            elif not closed and in_blink:
                in_blink = False
                end_idx = i
                duration_frames = end_idx - start_idx
                duration_sec = duration_frames / fps
                
                if duration_sec >= min_duration:
                    blinks.append((start_idx, end_idx))
        
        # Handle blink at end
        if in_blink:
             duration_frames = n_frames - start_idx
             duration_sec = duration_frames / fps
             if duration_sec >= min_duration:
                 blinks.append((start_idx, n_frames))

        duration_minutes = (n_frames / fps) / 60.0 if n_frames > 0 else 0
        rate = len(blinks) / duration_minutes if duration_minutes > 0 else 0
        
        # Calculate Blink Consistency (Coefficient of Variation)
        # CV = std / mean
        cv = 1.0 # Default to high variance (irregular/safe)
        
        if len(blinks) > 1:
            # Calculate intervals in seconds
            # Use geometric centers of blinks for intervals
            centers = [(s + e) / 2.0 for s, e in blinks]
            intervals = np.diff(centers) # Frames
            intervals_sec = intervals / fps
            
            if len(intervals_sec) > 0:
                mean_int = np.mean(intervals_sec)
                std_int = np.std(intervals_sec)
                if mean_int > 0:
                    cv = std_int / mean_int
        
        return {
            "blink_count": len(blinks),
            "blink_rate": rate,
            "blink_indices": blinks,
            "blink_interval_cv": cv
        }
