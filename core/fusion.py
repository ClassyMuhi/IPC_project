class FusionEngine:
    def __init__(self):
        pass

    def evaluate(self, blink_data, sync_data, texture_data, reliability_data, vsr_data=None):
        """
        Combines various forensic signals into a final score.
        
        Args:
            blink_data (dict): From EyeAnalysis.
            sync_data (dict): From SyncAnalysis.
            texture_data (dict): { "mean_score": float, "mean_variance": float }
            reliability_data (dict): { ... }
            vsr_data (dict, optional): { "visible_speech_ratio": float, "low_vsr": bool, ... }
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
            
        # --- Biological Constraint Gates ---
        bio_violation = False
        bio_reason = ""
        
        # 1. Low Rate Check (only if video is long enough to be sure, using sync_data frame count or generic check)
        # Using a loose check: if rate < 8.0
        if blink_rate < 8.0:
            bio_violation = True
            bio_reason = f"Sustained blink rate below natural human range ({blink_rate:.1f} < 8.0/min)"
        
        # 2. Robotic Regularity Check
        # If rate is somewhat low/normal but perfectly timed
        blink_cv = blink_data.get("blink_interval_cv", 1.0)
        if blink_rate < 15 and blink_cv < 0.25:
             bio_violation = True
             bio_reason = f"Unnatural blink regularity (CV {blink_cv:.2f} < 0.25)"
             
        if bio_violation:
            reasons.append(f"⛔ BIOLOGICAL ANOMALY: {bio_reason}")
            
        # 3. Lip Sync Analysis
        sync_score = 0
        max_corr = sync_data["max_corr"]
        lag = sync_data["lag_frames"]
        
        # Calculate raw sync score first
        if max_corr < 0.15:
            sync_score = 90
            reasons.append(f"Weak Lip-Audio Correlation ({max_corr:.2f})")
        elif max_corr < 0.3:
            sync_score = 40
            reasons.append(f"Moderate Lip-Audio Correlation ({max_corr:.2f})")
            
        if abs(lag) > 3:
            sync_score = max(sync_score, 80)
            reasons.append(f"Significant Audio Lag ({lag} frames)")

        # Apply VSR Weighting
        sync_weight_factor = 1.0
        sync_status = "Valid"
        
        if vsr_data:
            sync_weight_factor = vsr_data.get("sync_weight", 1.0)
            sync_status = vsr_data.get("sync_status_label", "Valid")
            
            if sync_weight_factor == 0.0:
                sync_score = 0 # Ignore raw score
                reasons.append(f"Sync Analysis Ignored (VSR: {vsr_data['visible_speech_ratio']:.2f})")
            elif sync_weight_factor < 1.0:
                # We will dampen the score itself, or handle it in fusion weights below
                reasons.append(f"Sync Analysis Down-weighted (VSR: {vsr_data['visible_speech_ratio']:.2f})")

        # 4. Texture Analysis
        texture_score = texture_data["mean_score"] * 100
        texture_val = texture_data["mean_variance"]
        
        if texture_score > 70:
            reasons.append(f"Unnatural Skin Texture (Smoothness Score: {int(texture_score)})")
        elif texture_score > 50:
            reasons.append(f"Suspicious Skin Texture (Score: {int(texture_score)})")
            
        # 5. Fusion Logic
        # Base Weights: Blink 30%, Sync 50%, Texture 20%
        w_blink = 0.3
        w_sync = 0.5 * sync_weight_factor
        w_texture = 0.2
        
        # Re-normalize if sync is down-weighted or removed
        total_weight = w_blink + w_sync + w_texture
        if total_weight > 0:
            w_blink /= total_weight
            w_sync /= total_weight
            w_texture /= total_weight
        
        final_score = (blink_score * w_blink) + (sync_score * w_sync) + (texture_score * w_texture)
        
        # Adjust Verdict Thresholds
        verdict = "REAL"
        if final_score > 65:
            verdict = "FAKE"
        elif final_score > 35:
            verdict = "SUSPICIOUS"
            
        # Special verdict for edited content (Low VSR)
        if sync_weight_factor == 0.0:
            if verdict == "REAL":
                verdict = "REAL (Edited Content)"
            elif verdict == "SUSPICIOUS":
                 # If suspicious due to blinking/texture but sync was ignored
                 verdict = "INCONCLUSIVE (Edited Content)"
        
        # --- Verdict Locking (Biological Constraints) ---
        if bio_violation:
            verdict = "SUSPICIOUS (Biological Anomaly Detected)"
            # Note: We do NOT force the score to a specific number, we just lock the label.
                 
        return {
            "verdict": verdict,
            "final_score": int(final_score),
            "breakdown": {
                "blink_score": blink_score,
                "sync_score": sync_score,
                "texture_score": int(texture_score),
                "blink_rate": blink_rate,
                "blink_interval_cv": blink_cv,
                "av_correlation": max_corr,
                "av_lag": lag,
                "texture_var": texture_val,
                "vsr_score": vsr_data.get("visible_speech_ratio", 1.0) if vsr_data else 1.0,
                "sync_status": sync_status
            },
            "reasons": reasons
        }
