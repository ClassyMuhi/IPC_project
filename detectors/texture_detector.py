import cv2
import numpy as np

class TextureDetector:
    """
    Member 4: Texture Analysis Module
    
    Goal: Detect unnatural skin smoothing and synthetic face textures.
    Method: Laplacian Variance on Face Crop.
    Logic:
        - Real skin: High variance (Natural noise, pores, details) -> Low Fake Score
        - Fake skin: Low variance (Over-smoothed, plastic-like) -> High Fake Score
    """
    
    def __init__(self):
        # Threshold below which we consider the face to be "smooth" (potentially fake)
        # This value might need tuning based on camera quality and resolution.
        # Typically, sharp images have variance > 100.
        # Adjusted to 60.0 for better compatibility with typical laptop webcams.
        self.blur_threshold = 60.0

    def process_frame(self, face_crop):
        """
        Analyze the texture of the face crop.
        
        Args:
            face_crop (numpy.ndarray): Cropped face image (BGR).
            
        Returns:
            float: Texture Score (0.0 to 1.0). 
                   Higher score = More likely FAKE (Smoother).
        """
        if face_crop is None or face_crop.size == 0:
            return 0.0

        # 1. Convert to Grayscale
        gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        
        # 2. Compute Laplacian Variance
        # cv2.Laplacian returns edge map. .var() gives the variance of that map.
        # High variance = sharp edges/texture. Low variance = smooth/blurry.
        laplacian_var = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
        
        # 3. Convert Variance to Fake Probability Score
        # We want: Low Variance -> High Fake Score (1.0)
        #          High Variance -> Low Fake Score (0.0)
        
        # Using a sigmoid-like mapping or simple inverse linear mapping.
        # Let's use a logistic function for smoother transition around the threshold.
        # score = 1 / (1 + e^( (variance - threshold) / scale ))
        # If variance = threshold, score = 0.5
        # If variance << threshold, score -> 1.0 (Fake)
        # If variance >> threshold, score -> 0.0 (Real)
        
        scale = 20.0 # Controls the steepness of the transition
        
        # Calculate argument for exp
        # val = (variance - threshold) / scale
        val = (laplacian_var - self.blur_threshold) / scale
        
        # Clip to prevent overflow/underflow in exp
        # np.exp(700) is approx limits of float64
        val = np.clip(val, -500, 500)
        
        score = 1.0 / (1.0 + np.exp(val))

        return score, laplacian_var
