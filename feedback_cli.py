#!/usr/bin/env python3
"""
CLI for feedback submission and accuracy reporting.

Usage:
    python feedback_cli.py list [--limit N] [--unlabeled]
    python feedback_cli.py submit <id> --label REAL/FAKE [--notes "text"]
    python feedback_cli.py accuracy
    python feedback_cli.py export <output.csv>
"""

import argparse
import sys

from database import (
    init_db, save_feedback, get_all_results, get_by_id,
    compute_metrics, print_report, export_csv, export_report_md, DEFAULT_DB
)

# Try importing tabulate for enhanced table formatting
try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


def cmd_list(args):
    """List all analyses in table format."""
    results = get_all_results(args.db)

    if not results:
        print("\n  No analyses found in the database.")
        print("  Run forensic_tool.py on a video to create an analysis.\n")
        return

    # Filter
    if args.unlabeled:
        results = [r for r in results if r['ground_truth'] is None]

    # Limit
    if args.limit:
        results = results[:args.limit]

    # Status icons
    status_icon = {
        'CORRECT': '✅',
        'WRONG': '❌',
        'PENDING': '⏳',
    }

    # Build rows
    table_rows = []
    for r in results:
        icon = status_icon.get(r['result_status'], '?')
        label = r['ground_truth'] if r['ground_truth'] else 'None'
        date = r['timestamp'][:16] if r['timestamp'] else '—'
        score = f"{r['final_score']:.2f}" if isinstance(r['final_score'], float) else str(r['final_score'])
        table_rows.append([
            r['id'],
            r['video_name'][:25],
            r['verdict'][:20],
            score,
            label,
            icon,
            date,
        ])

    headers = ['ID', 'Video', 'Verdict', 'Score', 'Label', 'Status', 'Date']

    if HAS_TABULATE:
        print(tabulate(table_rows, headers=headers, tablefmt='simple_outline'))
    else:
        # Simple column-aligned output
        print()
        fmt = "  {:<4} {:<25} {:<20} {:<7} {:<6} {:<8} {:<16}"
        print(fmt.format(*headers))
        print("  " + "─" * 90)
        for row in table_rows:
            print(fmt.format(*row))

    # Summary
    total = len(get_all_results(args.db))
    unlabeled = sum(1 for r in get_all_results(args.db) if r['ground_truth'] is None)
    print(f"\n  {total} total | {unlabeled} unlabeled\n")


def cmd_submit(args):
    """Submit feedback for an analysis."""
    label = args.label.strip().upper()
    if label not in ('REAL', 'FAKE'):
        print(f"  ❌ Invalid label '{args.label}'. Must be REAL or FAKE.")
        sys.exit(1)

    try:
        save_feedback(args.db, args.analysis_id, label, args.notes)
        print(f"\n  ✅ Labeled Analysis #{args.analysis_id} as {label}")

        if args.notes:
            print(f"     Notes: {args.notes}")

        # Show current accuracy if enough samples
        metrics = compute_metrics(args.db)
        if 'error' not in metrics:
            total = metrics['total_labeled']
            acc = metrics['overall_accuracy'] * 100
            print(f"  Current accuracy: {acc:.1f}% ({total} labeled samples)")
            if 'warning' in metrics:
                print(f"  ⚠️  {metrics['warning']}")
        print()

    except ValueError as e:
        print(f"\n  ❌ Error: {e}\n")
        sys.exit(1)


def cmd_accuracy(args):
    """Print accuracy report."""
    print_report(args.db)


def cmd_export(args):
    """Export labeled data to CSV."""
    export_csv(args.db, args.output)


def cmd_report(args):
    """Generate markdown accuracy report."""
    export_report_md(args.db, args.output)


def main():
    parser = argparse.ArgumentParser(
        description='Deepfake Detector — Feedback & Accuracy CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python feedback_cli.py list
  python feedback_cli.py list --unlabeled --limit 10
  python feedback_cli.py submit 1 --label FAKE --notes "obvious face swap"
  python feedback_cli.py accuracy
  python feedback_cli.py export results.csv
  python feedback_cli.py report
  python feedback_cli.py report my_report.md
        """
    )
    parser.add_argument('--db', default=DEFAULT_DB, help='Database path')

    subparsers = parser.add_subparsers(dest='command', required=True)

    # list
    p_list = subparsers.add_parser('list', help='List all analyses')
    p_list.add_argument('--limit', type=int, help='Max rows to display')
    p_list.add_argument('--unlabeled', action='store_true',
                        help='Show only unlabeled analyses')

    # submit
    p_submit = subparsers.add_parser('submit', help='Submit ground-truth feedback')
    p_submit.add_argument('analysis_id', type=int, help='Analysis ID to label')
    p_submit.add_argument('--label', required=True,
                          help='Ground truth: REAL or FAKE')
    p_submit.add_argument('--notes', default=None,
                          help='Optional notes about this label')

    # accuracy
    subparsers.add_parser('accuracy', help='Print accuracy report')

    # export
    p_export = subparsers.add_parser('export', help='Export labeled data to CSV')
    p_export.add_argument('output', help='Output CSV file path')

    # report
    p_report = subparsers.add_parser('report', help='Generate markdown accuracy report')
    p_report.add_argument('output', nargs='?', default='ACCURACY_REPORT.md',
                          help='Output file path (default: ACCURACY_REPORT.md)')

    args = parser.parse_args()

    # Initialize DB (safe to call multiple times)
    init_db(args.db)

    # Dispatch commands
    if args.command == 'list':
        cmd_list(args)
    elif args.command == 'submit':
        cmd_submit(args)
    elif args.command == 'accuracy':
        cmd_accuracy(args)
    elif args.command == 'export':
        cmd_export(args)
    elif args.command == 'report':
        cmd_report(args)


if __name__ == '__main__':
    main()
