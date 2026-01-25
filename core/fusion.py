class FusionEngine:
    def __init__(self):
        pass

    def evaluate(self, blink_data, sync_data, texture_data, reliability_data):
        """
        Combines various forensic signals into a final score.
        
        Args:
            blink_data (dict): From EyeAnalysis.
            sync_data (dict): From SyncAnalysis.
            texture_data (dict): { "mean_score": float, "mean_variance": float }
            reliability_data (dict): { ... }
        """
        score = 0
        reasons = []
        
        # 1. Reliability Check
        if reliability_data["percent_reliable"] < 0.4:
            return {
                "verdict": "INCONCLUSIVE",
                "final_score": 0,
                "breakdown": {
                    "blink_score": 0, "sync_score": 0, "texture_score": 0,
                    "blink_rate": 0, "av_correlation": 0, "av_lag": 0, "texture_var": 0
                },
                "reasons": ["Poor Video Quality / Extreme Head Angles"]
            }

        # 2. Blink Analysis
        blink_rate = blink_data["blink_rate"]
        blink_score = 0
        
        if blink_rate < 5:
            blink_score = 80
            reasons.append(f"Abnormally low blink rate ({blink_rate:.1f}/min)")
        elif blink_rate < 10:
            blink_score = 40
            reasons.append(f"Low blink rate ({blink_rate:.1f}/min)")
        elif blink_rate > 50:
            blink_score = 30
            reasons.append(f"High blink rate ({blink_rate:.1f}/min)")
            
        # 3. Lip Sync Analysis
        sync_score = 0
        max_corr = sync_data["max_corr"]
        lag = sync_data["lag_frames"]
        
        if max_corr < 0.15:
            sync_score = 90
            reasons.append(f"Weak Lip-Audio Correlation ({max_corr:.2f})")
        elif max_corr < 0.3:
            sync_score = 40
            reasons.append(f"Moderate Lip-Audio Correlation ({max_corr:.2f})")
            
        if abs(lag) > 3:
            sync_score = max(sync_score, 80)
            reasons.append(f"Significant Audio Lag ({lag} frames)")

        # 4. Texture Analysis
        # Score is 0 (real/sharp) to 1 (fake/smooth). We scale to 0-100.
        texture_score = texture_data["mean_score"] * 100
        texture_val = texture_data["mean_variance"]
        
        if texture_score > 70:
            reasons.append(f"Unnatural Skin Texture (Smoothness Score: {int(texture_score)})")
        elif texture_score > 50:
            reasons.append(f"Suspicious Skin Texture (Score: {int(texture_score)})")
            
        # 5. Fusion Logic
        # New Weights: Blink 30%, Sync 50%, Texture 20%
        # Texture is valuable but can be noisy on bad webcams.
        
        final_score = (blink_score * 0.3) + (sync_score * 0.5) + (texture_score * 0.2)
        
        # Adjust Verdict Thresholds
        verdict = "REAL"
        if final_score > 65:
            verdict = "FAKE"
        elif final_score > 35:
            verdict = "SUSPICIOUS"
            
        return {
            "verdict": verdict,
            "final_score": int(final_score),
            "breakdown": {
                "blink_score": blink_score,
                "sync_score": sync_score,
                "texture_score": int(texture_score),
                "blink_rate": blink_rate,
                "av_correlation": max_corr,
                "av_lag": lag,
                "texture_var": texture_val
            },
            "reasons": reasons
        }
