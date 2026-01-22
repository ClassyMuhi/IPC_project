
from ultralytics import YOLO
import mediapipe as mp
print("Imported YOLO and MediaPipe")
try:
    print(mp.solutions)
    print("Success")
except AttributeError as e:
    print(f"Attr Error: {e}")
