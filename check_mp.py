
import mediapipe as mp
print(f"MediaPipe path: {mp.__file__}")
try:
    print(dir(mp))
    print(f"Solutions found: {'solutions' in dir(mp)}")
    if 'solutions' in dir(mp):
        print(mp.solutions.face_mesh)
except Exception as e:
    print(f"Error: {e}")
