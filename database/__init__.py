"""
Database module for storing deepfake detection results and feedback.
"""

from .models import (
    init_db, save_analysis, save_feedback,
    get_all_results, get_by_id, DEFAULT_DB
)
from .accuracy import compute_metrics, print_report, export_csv, export_report_md

__all__ = [
    'init_db', 'save_analysis', 'save_feedback',
    'get_all_results', 'get_by_id', 'DEFAULT_DB',
    'compute_metrics', 'print_report', 'export_csv', 'export_report_md',
]
