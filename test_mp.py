import sys
print(f"Python executable: {sys.executable}")
print(f"Python path: {sys.path}")

try:
    import mediapipe as mp
    print(f"Mediapipe file: {mp.__file__}")
    print(f"Has solutions? {hasattr(mp, 'solutions')}")
    if hasattr(mp, 'solutions'):
        print(f"Solutions: {mp.solutions}")
        print(f"FaceMesh: {mp.solutions.face_mesh}")
except ImportError as e:
    print(f"ImportError: {e}")
except AttributeError as e:
    print(f"AttributeError: {e}")
except Exception as e:
    print(f"Error: {e}")
