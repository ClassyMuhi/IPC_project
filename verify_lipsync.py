from detectors.lipsync_detector import LipSyncDetector
import os

def test_lipsync():
    print("Initializing LipSyncDetector...")
    try:
        detector = LipSyncDetector()
        print("Initialization successful.")
    except Exception as e:
        print(f"FAILED to initialize: {e}")
        return

    # Dummy test to check method signatures
    print("Testing analyze_video with missing file...")
    result = detector.analyze_video("non_existent_video.mp4")
    print(f"Result for missing file: {result}")
    
    if result.get("lipsync_status") == "ERROR" and result.get("reason") == "File not found":
        print("PASS: Correctly handled missing file.")
    else:
        print("FAIL: Did not handle missing file correctly.")

if __name__ == "__main__":
    test_lipsync()
