
import cv2
import mediapipe as mp
print(f"CV2 version: {cv2.__version__}")
print(f"MediaPipe path: {mp.__file__}")
try:
    print(mp.solutions)
    print("Success accessing mp.solutions")
except AttributeError as e:
    print(f"Failure: {e}")
