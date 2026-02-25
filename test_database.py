"""
Unit tests for the database and feedback system.
"""

import os
import sys
import json
import csv
import tempfile
import unittest

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from database.models import init_db, save_analysis, save_feedback, get_all_results, get_by_id
from database.accuracy import compute_metrics, export_csv


def _make_db():
    """Create a temp database file and return its path."""
    fd, path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    init_db(path)
    return path


def _sample_analysis(**overrides):
    """Return a sample analysis dict with optional overrides."""
    data = {
        'video_name': 'test_video.mp4',
        'video_path': '/path/to/test_video.mp4',
        'verdict': 'FAKE',
        'final_score': 72.0,
        'blink_score': 80.0,
        'blink_rate': 4.5,
        'blink_interval_cv': 0.15,
        'sync_score': 90.0,
        'av_correlation': 0.12,
        'av_lag': 5,
        'texture_score': 65.0,
        'texture_var': 12.3,
        'vsr_score': 0.85,
        'sync_status': 'Valid',
        'percent_reliable': 0.91,
        'reasons': ['Low blink rate', 'Weak sync'],
        'output_dir': '/output',
    }
    data.update(overrides)
    return data


class TestInitDB(unittest.TestCase):
    def test_init_db_creates_tables(self):
        """Tables should exist after init_db."""
        db = _make_db()
        try:
            import sqlite3
            conn = sqlite3.connect(db)
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            table_names = [t[0] for t in tables]
            self.assertIn('analyses', table_names)
            self.assertIn('feedback', table_names)
            conn.close()
        finally:
            os.unlink(db)

    def test_init_db_idempotent(self):
        """Calling init_db twice should not raise."""
        db = _make_db()
        try:
            init_db(db)  # second call
        finally:
            os.unlink(db)


class TestSaveAnalysis(unittest.TestCase):
    def test_save_analysis_returns_id(self):
        """save_analysis should return a positive integer ID."""
        db = _make_db()
        try:
            aid = save_analysis(db, _sample_analysis())
            self.assertIsInstance(aid, int)
            self.assertGreater(aid, 0)
        finally:
            os.unlink(db)

    def test_save_analysis_data_retrievable(self):
        """Saved data should be retrievable via get_by_id."""
        db = _make_db()
        try:
            data = _sample_analysis(video_name='retrieve_test.mp4')
            aid = save_analysis(db, data)
            result = get_by_id(db, aid)
            self.assertIsNotNone(result)
            self.assertEqual(result['video_name'], 'retrieve_test.mp4')
            self.assertEqual(result['verdict'], 'FAKE')
            self.assertEqual(result['final_score'], 72.0)
        finally:
            os.unlink(db)

    def test_save_analysis_reasons_list(self):
        """A list of reasons should be stored as a JSON string."""
        db = _make_db()
        try:
            reasons = ['Reason A', 'Reason B']
            aid = save_analysis(db, _sample_analysis(reasons=reasons))
            result = get_by_id(db, aid)
            stored = json.loads(result['reasons'])
            self.assertEqual(stored, reasons)
        finally:
            os.unlink(db)

    def test_save_analysis_minimal(self):
        """Only required fields should be needed."""
        db = _make_db()
        try:
            aid = save_analysis(db, {
                'video_name': 'min.mp4',
                'verdict': 'REAL',
                'final_score': 10.0,
            })
            result = get_by_id(db, aid)
            self.assertIsNotNone(result)
            self.assertIsNone(result['blink_score'])
        finally:
            os.unlink(db)


class TestSaveFeedback(unittest.TestCase):
    def test_save_feedback_valid(self):
        """Valid feedback should be saved."""
        db = _make_db()
        try:
            aid = save_analysis(db, _sample_analysis())
            save_feedback(db, aid, 'FAKE')
            result = get_by_id(db, aid)
            self.assertEqual(result['ground_truth'], 'FAKE')
        finally:
            os.unlink(db)

    def test_save_feedback_case_insensitive(self):
        """Feedback label should accept mixed case."""
        db = _make_db()
        try:
            aid = save_analysis(db, _sample_analysis())
            save_feedback(db, aid, 'fake')
            result = get_by_id(db, aid)
            self.assertEqual(result['ground_truth'], 'FAKE')
        finally:
            os.unlink(db)

    def test_save_feedback_invalid_label(self):
        """Invalid label should raise ValueError."""
        db = _make_db()
        try:
            aid = save_analysis(db, _sample_analysis())
            with self.assertRaises(ValueError):
                save_feedback(db, aid, 'MAYBE')
        finally:
            os.unlink(db)

    def test_save_feedback_bad_id(self):
        """Nonexistent analysis_id should raise ValueError."""
        db = _make_db()
        try:
            with self.assertRaises(ValueError):
                save_feedback(db, 9999, 'REAL')
        finally:
            os.unlink(db)

    def test_save_feedback_resubmit(self):
        """Re-labeling should replace old feedback."""
        db = _make_db()
        try:
            aid = save_analysis(db, _sample_analysis())
            save_feedback(db, aid, 'REAL')
            result = get_by_id(db, aid)
            self.assertEqual(result['ground_truth'], 'REAL')

            # Re-label
            save_feedback(db, aid, 'FAKE', notes='Changed my mind')
            result = get_by_id(db, aid)
            self.assertEqual(result['ground_truth'], 'FAKE')
            self.assertEqual(result['feedback_notes'], 'Changed my mind')
        finally:
            os.unlink(db)


class TestGetResults(unittest.TestCase):
    def test_get_all_results_order(self):
        """Results should be returned most recent first."""
        db = _make_db()
        try:
            id1 = save_analysis(db, _sample_analysis(video_name='first.mp4'))
            id2 = save_analysis(db, _sample_analysis(video_name='second.mp4'))
            results = get_all_results(db)
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0]['id'], id2)  # most recent first
            self.assertEqual(results[1]['id'], id1)
        finally:
            os.unlink(db)

    def test_result_status_correct(self):
        """CORRECT status when verdict matches ground_truth."""
        db = _make_db()
        try:
            aid = save_analysis(db, _sample_analysis(verdict='FAKE'))
            save_feedback(db, aid, 'FAKE')
            result = get_by_id(db, aid)
            self.assertEqual(result['result_status'], 'CORRECT')
        finally:
            os.unlink(db)

    def test_result_status_wrong(self):
        """WRONG status when verdict doesn't match ground_truth."""
        db = _make_db()
        try:
            aid = save_analysis(db, _sample_analysis(verdict='FAKE'))
            save_feedback(db, aid, 'REAL')
            result = get_by_id(db, aid)
            self.assertEqual(result['result_status'], 'WRONG')
        finally:
            os.unlink(db)

    def test_result_status_pending(self):
        """PENDING status when no feedback exists."""
        db = _make_db()
        try:
            aid = save_analysis(db, _sample_analysis())
            result = get_by_id(db, aid)
            self.assertEqual(result['result_status'], 'PENDING')
        finally:
            os.unlink(db)

    def test_get_by_id_not_found(self):
        """get_by_id should return None for nonexistent ID."""
        db = _make_db()
        try:
            result = get_by_id(db, 9999)
            self.assertIsNone(result)
        finally:
            os.unlink(db)


class TestComputeMetrics(unittest.TestCase):
    def test_compute_metrics_known_data(self):
        """Verify metrics with known data."""
        db = _make_db()
        try:
            # 2 TP: predicted FAKE, actually FAKE
            for _ in range(2):
                aid = save_analysis(db, _sample_analysis(verdict='FAKE', final_score=80))
                save_feedback(db, aid, 'FAKE')

            # 1 TN: predicted REAL, actually REAL
            aid = save_analysis(db, _sample_analysis(verdict='REAL', final_score=20))
            save_feedback(db, aid, 'REAL')

            # 1 FP: predicted FAKE, actually REAL
            aid = save_analysis(db, _sample_analysis(verdict='FAKE', final_score=70))
            save_feedback(db, aid, 'REAL')

            # 1 FN: predicted REAL, actually FAKE
            aid = save_analysis(db, _sample_analysis(verdict='REAL', final_score=30))
            save_feedback(db, aid, 'FAKE')

            metrics = compute_metrics(db)

            self.assertEqual(metrics['total_labeled'], 5)
            self.assertEqual(metrics['confusion_matrix']['TP'], 2)
            self.assertEqual(metrics['confusion_matrix']['TN'], 1)
            self.assertEqual(metrics['confusion_matrix']['FP'], 1)
            self.assertEqual(metrics['confusion_matrix']['FN'], 1)

            # Accuracy = (2+1)/5 = 0.6
            self.assertAlmostEqual(metrics['overall_accuracy'], 0.6)

            # Precision = 2/(2+1) = 0.667
            self.assertAlmostEqual(metrics['precision'], 2/3, places=3)

            # Recall = 2/(2+1) = 0.667
            self.assertAlmostEqual(metrics['recall'], 2/3, places=3)
        finally:
            os.unlink(db)

    def test_compute_metrics_no_data(self):
        """Should return error key when no labeled data."""
        db = _make_db()
        try:
            metrics = compute_metrics(db)
            self.assertIn('error', metrics)
        finally:
            os.unlink(db)

    def test_compute_metrics_excludes_suspicious(self):
        """SUSPICIOUS verdicts should be excluded from accuracy."""
        db = _make_db()
        try:
            # SUSPICIOUS verdict — should be excluded
            aid = save_analysis(db, _sample_analysis(verdict='SUSPICIOUS'))
            save_feedback(db, aid, 'FAKE')

            # One normal entry
            aid = save_analysis(db, _sample_analysis(verdict='FAKE'))
            save_feedback(db, aid, 'FAKE')

            metrics = compute_metrics(db)
            self.assertEqual(metrics['total_labeled'], 1)  # only the non-suspicious one
        finally:
            os.unlink(db)


class TestExportCSV(unittest.TestCase):
    def test_export_csv(self):
        """CSV output should have correct columns and data."""
        db = _make_db()
        csv_path = tempfile.mktemp(suffix='.csv')
        try:
            aid = save_analysis(db, _sample_analysis(verdict='FAKE'))
            save_feedback(db, aid, 'FAKE')

            export_csv(db, csv_path)

            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['verdict'], 'FAKE')
            self.assertEqual(rows[0]['ground_truth'], 'FAKE')
            self.assertEqual(rows[0]['correct'], '1')
        finally:
            os.unlink(db)
            if os.path.exists(csv_path):
                os.unlink(csv_path)


if __name__ == '__main__':
    unittest.main()
