import cv2

class ForensicOverlay:
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        
    def draw_frame(self, frame, frame_data, summary, fps):
        """
        Draws forensic info on the frame.
        """
        # copy frame to avoid modifying original if needed
        # frame is usually a numpy array
        
        h, w = frame.shape[:2]
        
        # 1. Global Verdict Header
        verdict = summary["verdict"] # "FAKE", "REAL"
        score = summary["final_score"]
        
        color = (0, 255, 0) # Green
        if verdict == "FAKE": color = (0, 0, 255) # Red
        elif verdict == "SUSPICIOUS": color = (0, 255, 255) # Yellow
        
        # Top Bar
        cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
        header = f"FORENSIC ANALYZER | VERDICT: {verdict} ({score}%)"
        cv2.putText(frame, header, (20, 35), self.font, 0.8, color, 2)
        
        # 2. Face Info
        if frame_data.get("face_detected"):
            bbox = frame_data["bbox"] # x1, y1, x2, y2
            pose = frame_data["pose"]
            
            # Draw Box
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Draw Data Box (Side or Bottom)
            # Live Values
            metrics_y = bbox[3] + 20
            line_height = 25
            
            # Metrics Background
            cv2.rectangle(frame, (bbox[0], bbox[3]), (bbox[0]+200, bbox[3]+100), (0,0,0), -1)
            
            # Pose
            pitch = pose["pitch"]
            yaw = pose["yaw"]
            pose_txt = f"Pose: P{int(pitch)} Y{int(yaw)}"
            pose_color = (0, 255, 0)
            if abs(pitch) > 20 or abs(yaw) > 20:
                pose_color = (0, 0, 255) # Warning
            cv2.putText(frame, pose_txt, (bbox[0]+10, metrics_y), self.font, 0.5, pose_color, 1)
            
            # EAR/MAR labels are computed in global arrays, not stored in frame_data usually?
            # We need to pass them in or look them up.
            # For simplicity, if frame_data has them, great. If not, skip.
            # In the orchestration, we can inject 'ear' and 'mar' into frame_data before rendering.
            
            if "ear" in frame_data:
                cv2.putText(frame, f"EAR: {frame_data['ear']:.2f}", (bbox[0]+10, metrics_y+line_height), self.font, 0.5, (255, 255, 255), 1)
                
            if "mar" in frame_data:
                cv2.putText(frame, f"MAR: {frame_data['mar']:.2f}", (bbox[0]+10, metrics_y+2*line_height), self.font, 0.5, (255, 255, 255), 1)

        return frame
