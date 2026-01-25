import numpy as np

class LipAnalysis:
    def __init__(self):
        # MediaPipe Landmarks
        # Robust MAR Vertical Pairs (Inner/Outer mix can be good, but let's stick to outer for stability or robust mix)
        # Using the ones from previous LipSyncDetector:
        # Center: 13-14
        # Left Mid: 81-178
        # Right Mid: 311-402
        self.MAR_VERTICAL_PAIRS = [
            (13, 14),   # Inner Center
            (81, 178),  # Upper/Lower Lip Left
            (311, 402)  # Upper/Lower Lip Right
        ]
        self.LEFT_LIP_CORNER = 78
        self.RIGHT_LIP_CORNER = 308

    def calculate_mar(self, landmarks):
        """
        Computes robust Mouth Aspect Ratio (MAR).
        Averages vertical distances / horizontal distance.
        """
        def get_pt(idx):
             return np.array([landmarks[idx].x, landmarks[idx].y])

        # Vertical
        v_dist_sum = 0
        for p1_idx, p2_idx in self.MAR_VERTICAL_PAIRS:
            v_dist_sum += np.linalg.norm(get_pt(p1_idx) - get_pt(p2_idx))
        
        v_dist = v_dist_sum / len(self.MAR_VERTICAL_PAIRS)
        
        # Horizontal
        left = get_pt(self.LEFT_LIP_CORNER)
        right = get_pt(self.RIGHT_LIP_CORNER)
        h_dist = np.linalg.norm(left - right)
        
        if h_dist < 1e-6:
            return 0.0
            
        return v_dist / h_dist
