
import sys
try:
    import mediapipe as mp
    print(f"import mediapipe: OK, dir: {dir(mp)}")
    if hasattr(mp, 'solutions'):
        print("mp.solutions: FOUND")
    else:
        print("mp.solutions: NOT FOUND")
        
    try:
        from mediapipe.python import solutions
        print("from mediapipe.python import solutions: OK")
    except ImportError as e:
        print(f"from mediapipe.python import solutions: FAILED {e}")

except ImportError as e:
    print(f"import mediapipe: FAILED {e}")
