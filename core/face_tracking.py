import cv2
import numpy as np
import mediapipe as mp
import logging

class FaceTracker:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True, # Critical for Iris/Lips
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.logger = logging.getLogger(__name__)

        # 3D Model Points for PnP (Standard generic face model)
        # Nose tip, Chin, Left Eye Left Corner, Right Eye Right Corner, Left Mouth Corner, Right Mouth Corner
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, 330.0, -65.0),         # Chin (Down = +Y)
            (-225.0, -170.0, -135.0),    # Left Eye Left Corner (Up = -Y)
            (225.0, -170.0, -135.0),     # Right Eye Right Corner
            (-150.0, 150.0, -125.0),     # Left Mouth Corner (Down = +Y)
            (150.0, 150.0, -125.0)       # Right Mouth Corner
        ])
        
        # Landmark indices corresponding to model points
        # Nose(1), Chin(152), L_Eye_LC(33), R_Eye_RC(263), L_Mouth(61), R_Mouth(291)
        self.pose_indices = [1, 152, 33, 263, 61, 291]

    def process_frame(self, frame):
        """
        Detects face, landmarks, and estimates head pose.
        
        Args:
            frame (numpy.ndarray): BGR image.
            
        Returns:
            dict: {
                "bbox": (x1, y1, x2, y2),
                "landmarks": list of objects (x,y,z normalized),
                "pose": {"pitch": float, "yaw": float, "roll": float},
                "face_detected": bool
            }
        """
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return {"face_detected": False}
            
        # We only take the first face
        face_landmarks = results.multi_face_landmarks[0]
        landmarks = face_landmarks.landmark
        
        # 1. Bounding Box
        x_coords = [p.x for p in landmarks]
        y_coords = [p.y for p in landmarks]
        x1, y1 = int(min(x_coords) * w), int(min(y_coords) * h)
        x2, y2 = int(max(x_coords) * w), int(max(y_coords) * h)
        
        # Clamp to frame
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        # 2. Pose Estimation
        pose = self._estimate_pose(landmarks, (h, w))
        
        return {
            "face_detected": True,
            "bbox": (x1, y1, x2, y2),
            "landmarks": landmarks,
            "pose": pose
        }

    def _estimate_pose(self, landmarks, frame_size):
        """
        Solves PnP to get Pitch, Yaw, Roll.
        """
        h, w = frame_size
        image_points = []
        
        for idx in self.pose_indices:
            p = landmarks[idx]
            image_points.append((p.x * w, p.y * h))
            
        image_points = np.array(image_points, dtype="double")
        
        # Camera internals (approx)
        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")
        
        dist_coeffs = np.zeros((4, 1)) # Assume no lens distortion
        
        # Solve PnP
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, 
            image_points, 
            camera_matrix, 
            dist_coeffs, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            return {"pitch": 0, "yaw": 0, "roll": 0}
            
        # Project a 3D point (0, 0, 1000.0) onto the image plane.
        # We use this to check vector direction? No, let's get Euler angles.
        
        try:
            # Convert rotation vector to rotation matrix
            rmat, _ = cv2.Rodrigues(rotation_vector)
            
            # Decompose Projection Matrix to Euler Angles
            # Convention: Pitch (X), Yaw (Y), Roll (Z)
            # Sy = sqrt(R00 * R00 + R10 * R10)
            sy = np.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
            singular = sy < 1e-6
            
            if not singular:
                x = np.arctan2(rmat[2, 1], rmat[2, 2])
                y = np.arctan2(-rmat[2, 0], sy)
                z = np.arctan2(rmat[1, 0], rmat[0, 0])
            else:
                x = np.arctan2(-rmat[1, 2], rmat[1, 1])
                y = np.arctan2(-rmat[2, 0], sy)
                z = 0
            
            # Convert to degrees
            pitch = np.degrees(x)
            yaw = np.degrees(y)
            roll = np.degrees(z)
            
            return {"pitch": pitch, "yaw": yaw, "roll": roll}
            
        except Exception as e:
            self.logger.warning(f"Pose calculation error: {e}")
            return {"pitch": 0, "yaw": 0, "roll": 0}
