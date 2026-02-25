"""
Accuracy metrics computation and reporting for deepfake detection results.
"""

import csv
import os
from typing import Dict

# Try importing tabulate for enhanced table formatting
try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

from .models import DEFAULT_DB, _get_connection


# Module score keys and their display names
MODULE_KEYS = {
    'blink_score': 'Blink',
    'sync_score': 'Lip Sync',
    'texture_score': 'Texture',
    'vsr_score': 'VSR',
}


def compute_metrics(db_path: str = DEFAULT_DB) -> Dict:
    """
    Compute accuracy metrics from all labeled analyses.

    Returns dict with:
        - total_labeled, total_real, total_fake
        - overall_accuracy, precision, recall, f1_score
        - false_positive_rate, false_negative_rate
        - confusion_matrix: {TP, TN, FP, FN}
        - module_avg_correct, module_avg_wrong
        - error (only if no labeled data)
        - warning (if < 5 labeled samples)

    Confusion Matrix:
        TP = Predicted FAKE, Actually FAKE
        TN = Predicted REAL, Actually REAL
        FP = Predicted FAKE, Actually REAL
        FN = Predicted REAL, Actually FAKE
    """
    conn = _get_connection(db_path)
    try:
        # Only include rows that HAVE feedback (INNER JOIN)
        rows = conn.execute("""
            SELECT
                a.verdict, a.final_score,
                a.blink_score, a.sync_score, a.texture_score, a.vsr_score,
                f.ground_truth
            FROM analyses a
            INNER JOIN feedback f ON a.id = f.analysis_id
        """).fetchall()

        if not rows:
            return {'error': 'No labeled data available. Use feedback_cli.py to submit ground-truth labels.'}

        # Filter out SUSPICIOUS verdicts for accuracy calculation
        labeled_rows = []
        for row in rows:
            verdict_normalized = row['verdict'].split('(')[0].strip().upper()
            if verdict_normalized not in ('SUSPICIOUS', 'INCONCLUSIVE'):
                labeled_rows.append(dict(row))

        total_labeled = len(labeled_rows)

        if total_labeled == 0:
            return {'error': 'No non-SUSPICIOUS labeled data available for accuracy calculation.'}

        # Count ground truth
        total_real = sum(1 for r in labeled_rows if r['ground_truth'] == 'REAL')
        total_fake = sum(1 for r in labeled_rows if r['ground_truth'] == 'FAKE')

        # Confusion matrix
        tp = tn = fp = fn = 0
        correct_scores = {k: [] for k in MODULE_KEYS}
        wrong_scores = {k: [] for k in MODULE_KEYS}

        for r in labeled_rows:
            verdict_norm = r['verdict'].split('(')[0].strip().upper()
            gt = r['ground_truth'].strip().upper()

            # Map verdict to predicted class
            predicted_fake = verdict_norm == 'FAKE'
            actual_fake = gt == 'FAKE'

            if predicted_fake and actual_fake:
                tp += 1
                is_correct = True
            elif not predicted_fake and not actual_fake:
                tn += 1
                is_correct = True
            elif predicted_fake and not actual_fake:
                fp += 1
                is_correct = False
            else:  # not predicted_fake and actual_fake
                fn += 1
                is_correct = False

            # Collect module scores
            target = correct_scores if is_correct else wrong_scores
            for key in MODULE_KEYS:
                val = r.get(key)
                if val is not None:
                    target[key].append(val)

        # Compute metrics (handle division by zero)
        def safe_div(num, den):
            return num / den if den > 0 else 0.0

        accuracy = safe_div(tp + tn, total_labeled)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        fpr = safe_div(fp, total_real)
        fnr = safe_div(fn, total_fake)

        # Module averages
        def avg_list(lst):
            return sum(lst) / len(lst) if lst else 0.0

        module_avg_correct = {k: avg_list(v) for k, v in correct_scores.items()}
        module_avg_wrong = {k: avg_list(v) for k, v in wrong_scores.items()}

        result = {
            'total_labeled': total_labeled,
            'total_real': total_real,
            'total_fake': total_fake,
            'overall_accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'false_positive_rate': fpr,
            'false_negative_rate': fnr,
            'confusion_matrix': {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn},
            'module_avg_correct': module_avg_correct,
            'module_avg_wrong': module_avg_wrong,
        }

        if total_labeled < 5:
            result['warning'] = f'Only {total_labeled} labeled sample(s). Results may not be statistically meaningful.'

        return result
    finally:
        conn.close()


def print_report(db_path: str = DEFAULT_DB) -> None:
    """Print formatted accuracy report to stdout."""
    metrics = compute_metrics(db_path)

    if 'error' in metrics:
        print("\n" + "=" * 43)
        print("  DEEPFAKE DETECTOR — ACCURACY REPORT")
        print("=" * 43)
        print(f"\n  ⚠️  {metrics['error']}")
        print("\n  Use: python feedback_cli.py submit <id> --label REAL/FAKE")
        print("=" * 43)
        return

    total = metrics['total_labeled']
    fake = metrics['total_fake']
    real = metrics['total_real']
    cm = metrics['confusion_matrix']

    print()
    print("═" * 43)
    print("  DEEPFAKE DETECTOR — ACCURACY REPORT")
    print("═" * 43)

    if 'warning' in metrics:
        print(f"\n  ⚠️  WARNING: {metrics['warning']}")

    print(f"\n  Dataset: {total} labeled  ({fake} FAKE | {real} REAL)\n")

    # Core Metrics Table
    print("  CORE METRICS")
    print("  ┌─────────────────────┬─────────┐")
    print(f"  │ Overall Accuracy    │ {metrics['overall_accuracy']*100:5.1f}%  │")
    print(f"  │ Precision           │ {metrics['precision']*100:5.1f}%  │")
    print(f"  │ Recall              │ {metrics['recall']*100:5.1f}%  │")
    print(f"  │ F1 Score            │ {metrics['f1_score']*100:5.1f}%  │")
    print(f"  │ False Positive Rate │ {metrics['false_positive_rate']*100:5.1f}%  │")
    print(f"  │ False Negative Rate │ {metrics['false_negative_rate']*100:5.1f}%  │")
    print("  └─────────────────────┴─────────┘")

    # Confusion Matrix
    print("\n  CONFUSION MATRIX")
    print(f"                    Predicted FAKE   Predicted REAL")
    print(f"    Actual FAKE     TP = {cm['TP']:<12} FN = {cm['FN']}")
    print(f"    Actual REAL     FP = {cm['FP']:<12} TN = {cm['TN']}")

    # Module Averages
    print("\n  MODULE AVERAGES")
    mac = metrics['module_avg_correct']
    maw = metrics['module_avg_wrong']

    if HAS_TABULATE:
        table_data = []
        for key, name in MODULE_KEYS.items():
            c = mac.get(key, 0.0)
            w = maw.get(key, 0.0)
            diff = abs(c - w)
            table_data.append([name, f"{c:.3f}", f"{w:.3f}", f"±{diff:.3f}"])
        print(tabulate(
            table_data,
            headers=['Module', 'Correct', 'Wrong', 'Difference'],
            tablefmt='simple_outline',
        ))
    else:
        print("  ┌─────────────┬──────────┬──────────┬────────────┐")
        print("  │ Module      │ Correct  │ Wrong    │ Difference │")
        print("  ├─────────────┼──────────┼──────────┼────────────┤")
        for key, name in MODULE_KEYS.items():
            c = mac.get(key, 0.0)
            w = maw.get(key, 0.0)
            diff = abs(c - w)
            print(f"  │ {name:<11} │  {c:.3f}   │  {w:.3f}   │   ±{diff:.3f}   │")
        print("  └─────────────┴──────────┴──────────┴────────────┘")

    print()
    print("═" * 43)


def export_csv(db_path: str = DEFAULT_DB, output_path: str = 'accuracy_export.csv') -> None:
    """
    Export all labeled analyses to CSV file.

    Columns: All analyses columns + ground_truth + correct (1/0)
    """
    conn = _get_connection(db_path)
    try:
        rows = conn.execute("""
            SELECT a.*, f.ground_truth
            FROM analyses a
            INNER JOIN feedback f ON a.id = f.analysis_id
            ORDER BY a.id
        """).fetchall()

        if not rows:
            print("No labeled data to export.")
            return

        # Build CSV
        fieldnames = list(rows[0].keys()) + ['correct']

        with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            for row in rows:
                d = dict(row)
                verdict_norm = d['verdict'].split('(')[0].strip().upper()
                gt = d['ground_truth'].strip().upper()
                d['correct'] = 1 if verdict_norm == gt else 0
                writer.writerow(d)

        print(f"✅ Exported {len(rows)} labeled analyses to '{output_path}'")
    finally:
        conn.close()


def export_report_md(db_path: str = DEFAULT_DB, output_path: str = 'ACCURACY_REPORT.md') -> str:
    """
    Generate a styled Markdown accuracy report and write it to a file.

    Args:
        db_path: Path to SQLite database
        output_path: Output file path for the markdown report

    Returns:
        str: The path of the generated report file
    """
    from datetime import datetime

    metrics = compute_metrics(db_path)

    lines = []

    if 'error' in metrics:
        lines.append("# ⚠️ ACCURACY REPORT")
        lines.append("")
        lines.append(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        lines.append(f"> **{metrics['error']}**")
        lines.append("")
        lines.append("Use `python feedback_cli.py submit <id> --label REAL/FAKE` to add labels.")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        print(f"⚠️  Report generated (no data): {output_path}")
        return output_path

    # Determine overall status emoji
    acc = metrics['overall_accuracy']
    if acc >= 0.8:
        emoji = "🟢"
        status = "STRONG"
    elif acc >= 0.5:
        emoji = "🟡"
        status = "MODERATE"
    else:
        emoji = "🔴"
        status = "WEAK"

    cm = metrics['confusion_matrix']
    total = metrics['total_labeled']
    real = metrics['total_real']
    fake = metrics['total_fake']

    # --- Header ---
    lines.append(f"# {emoji} DEEPFAKE DETECTOR — ACCURACY REPORT")
    lines.append("")
    lines.append(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # Warning banner
    if 'warning' in metrics:
        lines.append(f"> ⚠️ **WARNING**: {metrics['warning']}")
        lines.append("")

    # --- Section 1: Executive Summary ---
    lines.append("## 1. Executive Summary")
    lines.append(f"### **Overall Accuracy: {acc*100:.1f}%** — {status}")
    lines.append(f"### **Dataset**: {total} labeled samples ({fake} FAKE | {real} REAL)")
    lines.append("")

    # --- Section 2: Core Metrics ---
    lines.append("---")
    lines.append("## 2. Core Metrics")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Overall Accuracy | **{metrics['overall_accuracy']*100:.1f}%** |")
    lines.append(f"| Precision | {metrics['precision']*100:.1f}% |")
    lines.append(f"| Recall (Sensitivity) | {metrics['recall']*100:.1f}% |")
    lines.append(f"| F1 Score | {metrics['f1_score']*100:.1f}% |")
    lines.append(f"| False Positive Rate | {metrics['false_positive_rate']*100:.1f}% |")
    lines.append(f"| False Negative Rate | {metrics['false_negative_rate']*100:.1f}% |")
    lines.append("")

    # --- Section 3: Confusion Matrix ---
    lines.append("---")
    lines.append("## 3. Confusion Matrix")
    lines.append("| | Predicted FAKE | Predicted REAL |")
    lines.append("| :--- | :---: | :---: |")
    lines.append(f"| **Actual FAKE** | TP = {cm['TP']} | FN = {cm['FN']} |")
    lines.append(f"| **Actual REAL** | FP = {cm['FP']} | TN = {cm['TN']} |")
    lines.append("")

    # --- Section 4: Module Averages ---
    lines.append("---")
    lines.append("## 4. Module Score Averages")
    lines.append("| Module | Correct Predictions | Wrong Predictions | Difference |")
    lines.append("| :--- | :---: | :---: | :---: |")
    mac = metrics['module_avg_correct']
    maw = metrics['module_avg_wrong']
    for key, name in MODULE_KEYS.items():
        c = mac.get(key, 0.0)
        w = maw.get(key, 0.0)
        diff = abs(c - w)
        lines.append(f"| {name} | {c:.3f} | {w:.3f} | ±{diff:.3f} |")
    lines.append("")

    # --- Section 5: Per-analysis detail ---
    lines.append("---")
    lines.append("## 5. Per-Analysis Results")

    conn = _get_connection(db_path)
    try:
        rows = conn.execute("""
            SELECT
                a.id, a.video_name, a.verdict, a.final_score,
                f.system_verdict, f.ground_truth
            FROM analyses a
            INNER JOIN feedback f ON a.id = f.analysis_id
            ORDER BY a.id
        """).fetchall()
    finally:
        conn.close()

    lines.append("| ID | Video | System Verdict | Ground Truth | Score | Result |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
    for row in rows:
        verdict_norm = row['verdict'].split('(')[0].strip().upper()
        gt = row['ground_truth'].strip().upper()
        result_icon = "✅" if verdict_norm == gt else "❌"
        score = f"{row['final_score']:.1f}" if isinstance(row['final_score'], float) else str(row['final_score'])
        sv = row['system_verdict'] if row['system_verdict'] else row['verdict']
        lines.append(f"| {row['id']} | {row['video_name']} | {sv} | {row['ground_truth']} | {score} | {result_icon} |")
    lines.append("")

    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"✅ Accuracy report saved to '{output_path}'")
    return output_path

