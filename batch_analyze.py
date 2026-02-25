#!/usr/bin/env python3
"""
Batch runner: Analyze ALL test videos at once, then interactively label them.

Usage:
    python batch_analyze.py                         # analyze all videos in test_videos/
    python batch_analyze.py --dir my_videos/        # custom video folder
    python batch_analyze.py --label-only            # skip analysis, jump to labeling
"""

import argparse
import os
import sys
import subprocess
import time

# Supported video extensions
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

# Project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def find_videos(video_dir):
    """Find all source video files (skip preprocessor intermediates)."""
    videos = []
    for f in sorted(os.listdir(video_dir)):
        name, ext = os.path.splitext(f)
        if ext.lower() not in VIDEO_EXTENSIONS:
            continue
        # Skip preprocessor artifacts (e.g., A_normalized_30fps.mp4)
        if '_normalized_' in name:
            continue
        videos.append(os.path.join(video_dir, f))
    return videos


def run_analysis(videos, output_base):
    """Run forensic_tool.py on each video."""
    total = len(videos)
    results = []

    for i, video_path in enumerate(videos, 1):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_dir = os.path.join(output_base, f"report_{video_name}")

        print()
        print("=" * 60)
        print(f"  [{i}/{total}] Analyzing: {os.path.basename(video_path)}")
        print(f"  Output → {output_dir}")
        print("=" * 60)

        start = time.time()
        try:
            result = subprocess.run(
                [sys.executable, 'forensic_tool.py', video_path,
                 '--output_dir', output_dir],
                cwd=PROJECT_ROOT,
                timeout=300,  # 5 min per video
            )
            elapsed = time.time() - start
            status = "✅ Done" if result.returncode == 0 else f"⚠️ Exit code {result.returncode}"
            results.append((video_name, status, f"{elapsed:.1f}s"))
        except subprocess.TimeoutExpired:
            results.append((video_name, "❌ Timeout", ">300s"))
        except Exception as e:
            results.append((video_name, f"❌ Error: {e}", "—"))

    # Summary
    print()
    print("=" * 60)
    print("  BATCH ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"\n  {'Video':<25} {'Status':<20} {'Time'}")
    print("  " + "─" * 55)
    for name, status, elapsed in results:
        print(f"  {name:<25} {status:<20} {elapsed}")
    print()
    return len([r for r in results if r[1].startswith("✅")])


def interactive_label(db_path):
    """Prompt user to label all unlabeled results."""
    # Import here to avoid issues if database module isn't ready
    sys.path.insert(0, PROJECT_ROOT)
    from database import init_db, get_all_results, save_feedback, compute_metrics

    init_db(db_path)
    results = get_all_results(db_path)
    unlabeled = [r for r in results if r['ground_truth'] is None]

    if not unlabeled:
        print("\n  ✅ All analyses are already labeled! No pending items.\n")
        return

    print()
    print("=" * 60)
    print("  LABEL YOUR RESULTS")
    print("  Type 'r' for REAL, 'f' for FAKE, 's' to skip")
    print("=" * 60)

    labeled_count = 0
    for r in unlabeled:
        print(f"\n  ID: {r['id']}  |  Video: {r['video_name']}")
        print(f"  Detector said: {r['verdict']}  (Score: {r['final_score']})")

        while True:
            choice = input("  Your label [r/f/s]: ").strip().lower()
            if choice in ('r', 'real'):
                save_feedback(db_path, r['id'], 'REAL')
                print("  → Labeled as REAL")
                labeled_count += 1
                break
            elif choice in ('f', 'fake'):
                save_feedback(db_path, r['id'], 'FAKE')
                print("  → Labeled as FAKE")
                labeled_count += 1
                break
            elif choice in ('s', 'skip', ''):
                print("  → Skipped")
                break
            else:
                print("  Invalid input. Use 'r' (REAL), 'f' (FAKE), or 's' (skip)")

    print(f"\n  ✅ Labeled {labeled_count} out of {len(unlabeled)} unlabeled analyses.\n")

    # Show accuracy if enough data
    metrics = compute_metrics(db_path)
    if 'error' not in metrics:
        acc = metrics['overall_accuracy'] * 100
        total = metrics['total_labeled']
        print(f"  📊 Current accuracy: {acc:.1f}% ({total} labeled samples)")
        print("  Run 'python feedback_cli.py accuracy' for the full report.\n")


def main():
    parser = argparse.ArgumentParser(
        description='Batch analyze all test videos and label results'
    )
    parser.add_argument('--dir', default='test_videos',
                        help='Directory containing video files (default: test_videos)')
    parser.add_argument('--output-base', default='batch_reports',
                        help='Base directory for output reports (default: batch_reports)')
    parser.add_argument('--label-only', action='store_true',
                        help='Skip analysis, jump straight to labeling')
    parser.add_argument('--db', default=None,
                        help='Database path (default: auto)')

    args = parser.parse_args()

    # Resolve paths
    video_dir = os.path.join(PROJECT_ROOT, args.dir)
    output_base = os.path.join(PROJECT_ROOT, args.output_base)

    # DB path
    if args.db:
        db_path = args.db
    else:
        from database.models import DEFAULT_DB
        db_path = DEFAULT_DB

    if not args.label_only:
        # Find videos
        if not os.path.isdir(video_dir):
            print(f"❌ Video directory not found: {video_dir}")
            sys.exit(1)

        videos = find_videos(video_dir)
        if not videos:
            print(f"❌ No video files found in: {video_dir}")
            sys.exit(1)

        print(f"\n  Found {len(videos)} videos in '{args.dir}':")
        for v in videos:
            print(f"    • {os.path.basename(v)}")

        # Create output base dir
        os.makedirs(output_base, exist_ok=True)

        # Run analysis
        success_count = run_analysis(videos, output_base)
        print(f"  {success_count}/{len(videos)} videos analyzed successfully.\n")

    # Interactive labeling
    interactive_label(db_path)


if __name__ == '__main__':
    main()
