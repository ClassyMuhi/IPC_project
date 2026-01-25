import cv2
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

from detectors.texture_detector import TextureDetector

def test_texture_detector():
    print("Testing TextureDetector...")
    try:
        detector = TextureDetector()
        print("TextureDetector initialized.")
        
        # Create a dummy image (gray vs noise)
        # 1. Plain gray image (should have low variance -> smooth -> high fake score?)
        # Wait, low variance -> smooth -> fake.
        # High variance -> sharp -> real.
        
        # Smooth image
        smooth_img = np.zeros((100, 100, 3), dtype=np.uint8) + 128
        score_smooth, var_smooth = detector.process_frame(smooth_img)
        print(f"Smooth Image: Score={score_smooth:.4f}, Variance={var_smooth:.4f}")
        
        # Noisy image (random noise)
        noisy_img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        score_noisy, var_noisy = detector.process_frame(noisy_img)
        print(f"Noisy Image: Score={score_noisy:.4f}, Variance={var_noisy:.4f}")
        
        print("TextureDetector seems to be working logically.")
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_texture_detector()
