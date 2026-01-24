import cv2
import numpy as np
import mediapipe as mp
import librosa
from moviepy import VideoFileClip
from scipy import signal
import os

class LipSyncDetector:
    def __init__(self):
        """
        Initialize LipSyncDetector.
        Uses MediaPipe for landmarks and Librosa/MoviePy for audio analysis.
        Improved with robust MAR calculation and Cross-Correlation.
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Robust MAR Landmarks (Vertical pairs)
        self.MAR_VERTICAL_PAIRS = [
            (13, 14),   # Center
            (81, 178),  # Left mid
            (311, 402)  # Right mid
        ]
        self.LEFT_LIP_CORNER = 78
        self.RIGHT_LIP_CORNER = 308

    def _calculate_mar(self, landmarks):
        """
        Calculate robust Mouth Aspect Ratio (MAR).
        Averages multiple vertical distances and divides by horizontal distance.
        """
        def get_pt(idx):
            return np.array([landmarks[idx].x, landmarks[idx].y])

        # Calculate average vertical distance
        v_dist_sum = 0
        for p1, p2 in self.MAR_VERTICAL_PAIRS:
            v_dist_sum += np.linalg.norm(get_pt(p1) - get_pt(p2))
        
        v_dist = v_dist_sum / len(self.MAR_VERTICAL_PAIRS)
        
        # Horizontal distance
        left = get_pt(self.LEFT_LIP_CORNER)
        right = get_pt(self.RIGHT_LIP_CORNER)
        h_dist = np.linalg.norm(left - right)

        if h_dist < 1e-6:
            return 0
        return v_dist / h_dist

    def extract_audio_features(self, video_path, fps):
        """
        Extract processed audio energy.
        Applies bandpass filter (300-3400Hz) to focus on speech.
        Returns Log-RMS energy resampled to video FPS.
        """
        temp_audio = "temp_audio_extract.wav"
        try:
            # Extract audio
            video = VideoFileClip(video_path)
            if video.audio is None:
                print("No audio track found.")
                return None
                
            video.audio.write_audiofile(temp_audio, logger=None, fps=16000)
            video.close()
            
            # Load
            y, sr = librosa.load(temp_audio, sr=16000)
            
            # Cleanup
            if os.path.exists(temp_audio):
                os.remove(temp_audio)
            
            # Bandpass Filter (Speech range)
            b, a = signal.butter(4, [300, 3400], btype='bandpass', fs=sr)
            y_filtered = signal.lfilter(b, a, y)
            
            # Calculate RMS Energy per frame
            if fps <= 0: fps = 30
            hop_length = int(sr / fps)
            if hop_length <= 0: hop_length = 512
            
            # RMS
            rms = librosa.feature.rms(y=y_filtered, frame_length=hop_length*2, hop_length=hop_length)[0]
            
            # Log transform (handling zeros) and Normalize
            rms = np.log1p(rms * 1000) # Scaling before log helps
            
            if np.max(rms) > 0:
                rms = (rms - np.min(rms)) / (np.max(rms) - np.min(rms))
                
            return rms
        except Exception as e:
            print(f"Error extracting audio: {e}")
            if os.path.exists(temp_audio):
                try: os.remove(temp_audio)
                except: pass
            return None

    def analyze_video(self, video_path):
        """
        Analyze Lip Sync using Cross-Correlation.
        Checks for best correlation within a +/- 0.5s window.
        """
        if not os.path.exists(video_path):
            return {"lipsync_score": 0, "lipsync_status": "ERROR", "reason": "File not found"}

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0: fps = 30 
        
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mar_list = []
        
        while True:
            ret, frame = cap.read()
            if not ret: break
                
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)
            
            mar = 0.0
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                mar = self._calculate_mar(landmarks)
                
            mar_list.append(mar)
            
        cap.release()
        
        audio_energy = self.extract_audio_features(video_path, fps)
        
        if len(mar_list) == 0 or audio_energy is None:
             return {
                 "lipsync_score": 0, 
                 "lipsync_status": "FAILED", 
                 "reason": "No faces or no audio",
                 "correlation": 0.0
             }

        # Align lengths
        min_len = min(len(mar_list), len(audio_energy))
        mar_arr = np.array(mar_list[:min_len])
        aud_arr = audio_energy[:min_len]
        
        # Normalize MAR
        if np.max(mar_arr) > np.min(mar_arr):
            mar_arr = (mar_arr - np.min(mar_arr)) / (np.max(mar_arr) - np.min(mar_arr))
        
        # Smooth MAR (Moving Average)
        win_size = 3
        mar_arr = np.convolve(mar_arr, np.ones(win_size)/win_size, mode='same')
        
        # Cross Correlation
        # Window size for shift: +/- 15 frames (approx 0.5s at 30fps)
        max_shift = 15
        best_corr = -1.0
        best_shift = 0
        
        # If signal is too short for shift, just do direct corr
        if len(mar_arr) < max_shift * 2:
             if np.std(mar_arr) > 1e-6 and np.std(aud_arr) > 1e-6:
                best_corr, _ = signal.pearsonr(mar_arr, aud_arr)
        else:
            # Manual shift loop
            for shift in range(-max_shift, max_shift + 1):
                if shift < 0:
                    m = mar_arr[-shift:]
                    a = aud_arr[:len(m)]
                elif shift > 0:
                    m = mar_arr[:len(mar_arr)-shift]
                    a = aud_arr[shift:]
                else:
                    m = mar_arr
                    a = aud_arr
                
                if len(m) > 10 and np.std(m) > 1e-6 and np.std(a) > 1e-6:
                    corr = np.corrcoef(m, a)[0, 1]
                    if corr > best_corr:
                        best_corr = corr
                        best_shift = shift
                        
        # Penalize large shifts (Real videos shouldn't be > 200ms out of sync usually)
        # Penalty: -0.01 per frame of shift
        shift_penalty = 0.01 * abs(best_shift)
        final_corr = max(0, best_corr - shift_penalty)

        # Final Score Logic
        # > 0.4 -> Score 0
        # < 0.1 -> Score 30
        
        if final_corr > 0.4:
            fake_score = 0
        elif final_corr < 0.1:
            fake_score = 30
        else:
            # Linear Map: 0.1->30, 0.4->0
            fake_score = -100 * (final_corr - 0.1) + 30
            fake_score = max(0, min(30, int(fake_score)))
            
        status = "MATCH" if fake_score < 20 else "MISMATCH"
        
        return {
            "lipsync_score": int(fake_score),
            "lipsync_status": status,
            "correlation": float(best_corr),
            "mar_series": mar_arr.tolist(),
            "audio_series": aud_arr.tolist()
        }
