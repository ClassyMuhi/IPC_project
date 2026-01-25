import matplotlib.pyplot as plt
import os
import numpy as np

class SignalPlotter:
    def __init__(self, output_dir):
        self.output_dir = output_dir

    def plot_signals(self, ear, mar, audio, fps, blinks):
        """
        Plots aligned time-series signals.
        """
        # Time axis
        t = np.arange(len(ear)) / fps
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        # 1. EAR & Blinks
        ax1.plot(t, ear, label="EAR (Smoothed)", color='blue', alpha=0.7)
        ax1.set_ylabel("Eye Aspect Ratio")
        ax1.set_title("Eye Blink Analysis")
        ax1.grid(True, alpha=0.3)
        
        # Mark blinks
        for blink in blinks:
            # blink is (start_idx, end_idx)
            start_t = blink[0] / fps
            end_t = blink[1] / fps
            ax1.axvspan(start_t, end_t, color='red', alpha=0.2, label="_Blink")
            
        # 2. MAR & Audio Energy
        # Resize audio to match mar if needed (should be same/similar)
        min_len = min(len(mar), len(audio))
        t_short = t[:min_len]
        
        ax2.plot(t_short, mar[:min_len], label="MAR (Mouth)", color='green')
        ax2.plot(t_short, audio[:min_len], label="Audio Energy", color='orange', alpha=0.7)
        ax2.set_ylabel("Normalized Value")
        ax2.set_xlabel("Time (seconds)")
        ax2.set_title("Lip-Sync Analysis (Mouth vs Audio)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "signal_analysis.png"))
        plt.close()

    def plot_correlation(self, lags, corr, best_lag):
        """
        Plots Cross-Correlation Curve.
        """
        fig, ax = plt.subplots(figsize=(8, 4))
        
        ax.plot(lags, corr, color='purple')
        ax.axvline(best_lag, color='red', linestyle='--', label=f"Peak Lag: {best_lag}")
        ax.axvline(0, color='black', alpha=0.3)
        
        ax.set_title("Audio-Visual Cross Correlation")
        ax.set_xlabel("Lag (Frames)")
        ax.set_ylabel("Correlation Coefficient")
        ax.legend()
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "correlation_analysis.png"))
        plt.close()
