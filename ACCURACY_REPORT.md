# 🟢 DEEPFAKE DETECTOR — ACCURACY REPORT

**Date**: 2026-03-05 21:52:36

## 1. Executive Summary
### **Overall Accuracy: 93.3%** — STRONG
### **Dataset**: 15 labeled samples (4 FAKE | 11 REAL)

---
## 2. Core Metrics
| Metric | Value |
| :--- | :--- |
| Overall Accuracy | **93.3%** |
| Precision | 100.0% |
| Recall (Sensitivity) | 75.0% |
| F1 Score | 85.7% |
| False Positive Rate | 0.0% |
| False Negative Rate | 25.0% |

---
## 3. Confusion Matrix
| | Predicted FAKE | Predicted REAL |
| :--- | :---: | :---: |
| **Actual FAKE** | TP = 3 | FN = 1 |
| **Actual REAL** | FP = 0 | TN = 11 |

---
## 4. Module Score Averages
| Module | Correct Predictions | Wrong Predictions | Difference |
| :--- | :---: | :---: | :---: |
| Blink | 10.714 | 30.000 | ±19.286 |
| Lip Sync | 62.143 | 0.000 | ±62.143 |
| Texture | 21.000 | 3.000 | ±18.000 |
| VSR | 0.653 | 1.000 | ±0.347 |

---
## 5. Per-Analysis Results
| ID | Video | System Verdict | Ground Truth | Score | Result |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | A.mp4 | REAL | REAL | 9.0 | ✅ |
| 2 | D.mp4 | SUSPICIOUS | FAKE | 41.0 | ❌ |
| 3 | Fake_1.mp4 | SUSPICIOUS | FAKE | 48.0 | ❌ |
| 4 | Fake_2.mp4 | SUSPICIOUS (Biological Anomaly Detected) | FAKE | 12.0 | ❌ |
| 5 | Fake_3.mp4 | SUSPICIOUS (Biological Anomaly Detected) | FAKE | 45.0 | ❌ |
| 6 | Real_1.mp4 | REAL | REAL | 31.0 | ✅ |
| 7 | Real_2.mp4 | REAL | REAL | 27.0 | ✅ |
| 10 | Real_5.mp4 | REAL | REAL | 21.0 | ✅ |
| 11 | Tom.mp4 | SUSPICIOUS | FAKE | 45.0 | ❌ |
| 12 | Will.mp4 | FAKE | FAKE | 66.0 | ✅ |
| 13 | A.mp4 | REAL | FAKE | 9.0 | ❌ |
| 14 | D.mp4 | SUSPICIOUS | REAL | 41.0 | ❌ |
| 15 | Fake_1.mp4 | SUSPICIOUS | FAKE | 48.0 | ❌ |
| 16 | Fake_2.mp4 | SUSPICIOUS (Biological Anomaly Detected) | FAKE | 12.0 | ❌ |
| 17 | Fake_3.mp4 | SUSPICIOUS (Biological Anomaly Detected) | FAKE | 45.0 | ❌ |
| 18 | Real_1.mp4 | REAL | REAL | 31.0 | ✅ |
| 19 | Real_2.mp4 | REAL | REAL | 27.0 | ✅ |
| 20 | Real_3.mp4 | SUSPICIOUS | REAL | 45.0 | ❌ |
| 21 | Real_4.mp4 | SUSPICIOUS | FAKE | 49.0 | ❌ |
| 22 | Real_5.mp4 | REAL | REAL | 21.0 | ✅ |
| 23 | Tom.mp4 | SUSPICIOUS | FAKE | 45.0 | ❌ |
| 24 | Will.mp4 | FAKE | FAKE | 66.0 | ✅ |
| 25 | A.mp4 | REAL | REAL | 9.0 | ✅ |
| 26 | D.mp4 | SUSPICIOUS | FAKE | 41.0 | ❌ |
| 27 | Fake_1.mp4 | SUSPICIOUS | FAKE | 48.0 | ❌ |
| 28 | Fake_2.mp4 | SUSPICIOUS (Biological Anomaly Detected) | FAKE | 12.0 | ❌ |
| 29 | Fake_3.mp4 | SUSPICIOUS (Biological Anomaly Detected) | FAKE | 45.0 | ❌ |
| 30 | Real_1.mp4 | REAL | REAL | 31.0 | ✅ |
| 31 | Real_2.mp4 | REAL | REAL | 27.0 | ✅ |
| 32 | Real_3.mp4 | SUSPICIOUS | REAL | 45.0 | ❌ |
| 33 | Real_4.mp4 | SUSPICIOUS | FAKE | 49.0 | ❌ |
| 34 | Real_5.mp4 | REAL | REAL | 21.0 | ✅ |
| 35 | Tom.mp4 | SUSPICIOUS | FAKE | 45.0 | ❌ |
| 36 | Will.mp4 | FAKE | FAKE | 66.0 | ✅ |

