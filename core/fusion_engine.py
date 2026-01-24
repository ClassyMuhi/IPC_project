class FusionEngine:
    """
    Member 4: Fusion Engine
    
    Goal: Combine multiple weak signals into one strong decision.
    Logic: Weighted sum of Blink, LipSync, and Texture scores.
    """
    
    def __init__(self):
        # Weighted fusion formula
        self.weights = {
            "blink": 0.33,
            "lipsync": 0.33,
            "texture": 0.34
        }
        self.threshold = 0.50

    def fuse_scores(self, blink_score, lipsync_score, texture_score):
        """
        Combine scores to produce a final verdict.
        
        Args:
            blink_score (float): Probability of fake based on blinking (0-1).
            lipsync_score (float): Probability of fake based on lipsync (0-1).
            texture_score (float): Probability of fake based on texture (0-1).
            
        Returns:
            dict: Final decision and breakdown.
        """
        
        # Calculate weighted sum
        final_score = (blink_score * self.weights["blink"]) + \
                      (lipsync_score * self.weights["lipsync"]) + \
                      (texture_score * self.weights["texture"])
                      
        # Determine Verdict
        verdict = "FAKE" if final_score >= self.threshold else "REAL"
        
        return {
            "final_score": round(final_score, 2),
            "verdict": verdict,
            "breakdown": {
                "blink": round(blink_score, 2),
                "lipsync": round(lipsync_score, 2),
                "texture": round(texture_score, 2)
            }
        }
