from detectors.lipsync_detector import LipSyncDetector
import os

def main():
    test_dir = "test_videos"
    if not os.path.exists(test_dir):
        print(f"Directory '{test_dir}' does not exist.")
        return

    files = [f for f in os.listdir(test_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
    if not files:
        print(f"No video files found in '{test_dir}'.")
        return

    detector = LipSyncDetector()
    
    print(f"Found {len(files)} videos. Analyzing all...")
    print("-" * 50)

    for filename in files:
        filepath = os.path.join(test_dir, filename)
        print(f"Analyzing: {filename}")
        try:
            result = detector.analyze_video(filepath)
            
            if "error" in result:
                print(f"  ERROR: {result['error']}")
            else:
                score = result['lipsync_score']
                status = result['lipsync_status']
                corr = result['correlation']
                print(f"  Score: {score} (0=Real, 30=Fake)")
                print(f"  Status: {status}")
                print(f"  Correlation: {corr:.4f}")
        except Exception as e:
            print(f"  CRASHED: {e}")
        print("-" * 50)

if __name__ == "__main__":
    main()
