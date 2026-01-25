import librosa
import numpy as np
import scipy.signal as signal
import logging

class AudioAnalysis:
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr
        self.logger = logging.getLogger(__name__)

    def extract_energy(self, audio_path, fps):
        """
        Loads audio, applies bandpass, and extracts energy signal aligned to video FPS.
        
        Args:
            audio_path (str): Path to WAV.
            fps (float): Video FPS (e.g. 30).
            
        Returns:
            np.array: Energy signal (length = audio_duration * fps).
        """
        if not audio_path:
            return None
            
        try:
            y, sr = librosa.load(audio_path, sr=self.target_sr)
            
            # Bandpass Filter (Speech Range: 300Hz - 3400Hz)
            b, a = signal.butter(4, [300, 3400], btype='bandpass', fs=sr)
            y_filtered = signal.lfilter(b, a, y)
            
            # RMS Energy
            # Hop length = samples per video frame
            hop_length = int(sr / fps)
            frame_length = hop_length * 2
            
            if hop_length <= 0:
                hop_length = 512
                
            rms = librosa.feature.rms(y=y_filtered, frame_length=frame_length, hop_length=hop_length, center=True)[0]
            
            # Log Transform & Normalize
            # log1p(x * scale) makes small values visible
            rms_log = np.log1p(rms * 1000) 
            
            # Normalize to 0-1
            if np.max(rms_log) > 0:
                rms_norm = (rms_log - np.min(rms_log)) / (np.max(rms_log) - np.min(rms_log))
            else:
                rms_norm = rms_log
                
            return rms_norm
            
        except Exception as e:
            self.logger.error(f"Audio analysis failed: {e}")
            return None
