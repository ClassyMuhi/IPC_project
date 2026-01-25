import cv2
import numpy as np

class TextureAnalysis:
    def __init__(self, blur_threshold=60.0):
        self.blur_threshold = blur_threshold

    def analyze_texture(self, frame, bbox):
        """
        Analyze the texture of the face within the bbox.
        """
        if bbox is None:
            return 0.0, 0.0
            
        x1, y1, x2, y2 = bbox
        # Crop
        face_crop = frame[y1:y2, x1:x2]
        
        if face_crop.size == 0:
            return 0.0, 0.0

        # Gray
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        
        # Laplacian
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Score (Logistic Function same as before)
        scale = 20.0
        val = (laplacian_var - self.blur_threshold) / scale
        val = np.clip(val, -500, 500)
        score = 1.0 / (1.0 + np.exp(val))
        
        return score, laplacian_var
