import numpy as np
import scipy.signal as signal

class SyncAnalysis:
    def __init__(self, fps=30):
        self.fps = fps

    def analyze_sync(self, mar_signal, audio_signal, max_lag_frames=15):
        """
        Performs Cross-Correlation between MAR (Video) and Audio Energy.
        
        Args:
            mar_signal (list/np.array): Visual signal.
            audio_signal (list/np.array): Audio signal (same length).
            max_lag_frames (int): Max lag to check (e.g. 15 frames = 0.5s @ 30fps).
            
        Returns:
            dict: {
                "max_corr": float (0-1),
                "lag_frames": int,
                "lag_seconds": float,
                "is_synced": bool
            }
        """
        # Ensure numpy arrays
        v = np.array(mar_signal)
        a = np.array(audio_signal)
        
        # Determine min length to handle slight mismatches
        min_len = min(len(v), len(a))
        v = v[:min_len]
        a = a[:min_len]
        
        # Normalize signals (Zero mean, Unit variance) for correlation coefficient
        if np.std(v) > 0:
            v_norm = (v - np.mean(v)) / np.std(v)
        else:
            v_norm = v
            
        if np.std(a) > 0:
            a_norm = (a - np.mean(a)) / np.std(a)
        else:
            a_norm = a
            
        # Cross Correlation
        # mode='full' returns convolution of size N+M-1. 
        # Lag 0 is at index N-1 (if equal length)
        correlation = signal.correlate(v_norm, a_norm, mode='full')
        lags = signal.correlation_lags(len(v_norm), len(a_norm), mode='full')
        
        # Normalize correlation by length to get -1 to 1 range (approx)
        correlation /= len(v_norm)
        
        # Limit to search window
        window_mask = (lags >= -max_lag_frames) & (lags <= max_lag_frames)
        valid_lags = lags[window_mask]
        valid_corr = correlation[window_mask]
        
        if len(valid_corr) == 0:
            return {
                "max_corr": 0, "lag_frames": 0, "lag_seconds": 0, "is_synced": False,
                "lags": [], "correlation": []
            }
            
        # Find peak
        peak_idx = np.argmax(valid_corr)
        max_corr = valid_corr[peak_idx]
        best_lag = valid_lags[peak_idx]
        
        return {
            "max_corr": float(max_corr),
            "lag_frames": int(best_lag),
            "lag_seconds": float(best_lag / self.fps),
            "is_synced": abs(best_lag) < 3 and max_corr > 0.15,
            "lags": valid_lags.tolist(),
            "correlation": valid_corr.tolist()
        }
