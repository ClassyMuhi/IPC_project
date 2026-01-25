import cv2

class UIOverlay:
    """
    Member 4: UI Overlay System
    
    Goal: Show judges WHAT the system sees and WHY it decided.
    """
    
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        
    def draw_overlay(self, frame, bbox, fusion_result, module_status=None):
        """
        Draw the final analysis overlay on the frame.
        
        Args:
            frame (numpy.ndarray): The video frame.
            bbox (list): [x1, y1, x2, y2] of the face.
            fusion_result (dict): Output from FusionEngine.
            module_status (dict): Optional detailed status of each module.
        """
        if bbox:
            x1, y1, x2, y2 = bbox
            
            # --- 1. Face Bounding Box ---
            color = (0, 0, 255) if fusion_result["verdict"] == "FAKE" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # --- 2. Verdict Label ---
            verdict_text = f"VERDICT: {fusion_result['verdict']}"
            cv2.putText(frame, verdict_text, (x1, y1 - 40), 
                        self.font, 1.0, color, 3)
            
            # --- 3. Confidence Bar ---
            # Draw a background bar
            bar_x = x1
            bar_y = y1 - 20
            bar_width = 200
            bar_height = 15
            
            score = fusion_result["final_score"]
            fill_width = int(bar_width * score)
            
            # Background (Gray)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
            # Fill (Red for Fake, Green for Real - Wait, high score is Fake, so high fill = Fake)
            bar_color = (0, 0, 255) # Red fill for "Fake Score"
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), bar_color, -1)
            
            # Confidence Text
            conf_text = f"{int(score * 100)}%"
            cv2.putText(frame, conf_text, (bar_x + bar_width + 10, bar_y + 12), 
                        self.font, 0.6, (255, 255, 255), 2)

            # --- 4. Module Status ---
            # Show breakdown on the side or below
            breakdown = fusion_result["breakdown"]
            
            text_y = y2 + 30
            spacing = 25
            
            # Blink
            blink_color = (0, 0, 255) if breakdown["blink"] > 0.5 else (0, 255, 0)
            cv2.putText(frame, f"Blink Risk: {breakdown['blink']}", (x1, text_y), 
                        self.font, 0.6, blink_color, 2)
            
            # LipSync
            text_y += spacing
            lip_color = (0, 0, 255) if breakdown["lipsync"] > 0.5 else (0, 255, 0)
            cv2.putText(frame, f"LipSync Risk: {breakdown['lipsync']}", (x1, text_y), 
                        self.font, 0.6, lip_color, 2)
            
            # Texture
            text_y += spacing
            tex_color = (0, 0, 255) if breakdown["texture"] > 0.5 else (0, 255, 0)
            cv2.putText(frame, f"Texture Risk: {breakdown['texture']}", (x1, text_y), 
                        self.font, 0.6, tex_color, 2)
                        
            # Texture Raw Variance (Debug Info)
            text_y += spacing
            # Yellow for debug info
            var_val = breakdown.get("texture_var", 0.0)
            cv2.putText(frame, f"Texture Var: {var_val}", (x1, text_y), 
                        self.font, 0.6, (0, 255, 255), 2)
                        
        else:
            # No face detected
            pass

        return frame
