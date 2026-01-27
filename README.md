# 🎭 Deepfake & Edited Video Forensic Analysis System

## 📌 Project Overview
This project is an AI-based forensic tool designed to **analyze videos and detect deepfakes, dubbing, and edited content** by combining audio-visual synchronization, biological signals, and visibility-aware logic.  
Unlike traditional deepfake detectors, this system is **robust to real-world edits** such as cuts, B-roll, and interview-style videos.

---

## 🎯 Problem Statement
Most existing deepfake detection systems falsely flag **edited but real videos** (news clips, interviews, reels) as fake due to broken lip-sync or missing face frames.  
At the same time, **high-quality deepfakes** often bypass detection by maintaining good sync and visual texture.

---

## 💡 Our Solution
We introduce **context-aware forensic analysis** using:
- **Visible Speech Ratio (VSR)** to handle edited videos
- **Organic Blink Detection** using biological constraints
- **Multi-signal fusion** instead of single-metric decisions

This ensures:
- Real edited videos are **not falsely accused**
- High-quality deepfakes are **not wrongly trusted**

---

## 🧠 Key Features

### 1️⃣ Visible Speech Ratio (VSR)
- Measures how often a speaker’s face is visible **while speech is active**
- Automatically disables lip-sync penalties when face visibility is low
- Prevents false positives on interviews, reels, and cut-heavy videos

### 2️⃣ Audio-Visual Correlation Analysis
- Quantifies lip movement vs audio alignment
- Detects dubbing and synthetic speech mismatches
- Robust to minor delays (±2–3 frames)

### 3️⃣ Organic Blink Detector (Biological Constraints)
- Detects **unnatural blink rates** and **robotic regularity**
- Enforces hard biological rules:
  - Extremely low blink rate → suspicious
  - Perfectly timed blinks → suspicious
- Ensures biologically impossible videos are **never classified as REAL**

### 4️⃣ Fusion-Based Verdict Engine
- Combines sync, texture, blink, VSR, and reliability scores
- Applies **hard overrides** for biological anomalies
- Outputs interpretable verdicts:
  - `REAL`
  - `REAL (Edited Content)`
  - `SUSPICIOUS`
  - `SUSPICIOUS (Biological Anomaly Detected)`

---

## 📊 Output Report Structure
Each analyzed video produces a detailed forensic report containing:
- Final verdict with confidence score
- Risk factors and warnings
- Blink rate and variability
- AV sync correlation and lag
- Skin texture statistics
- Data reliability indicator
- Signal and correlation visualizations

---

## 🧪 Verification Strategy
- Tested on real interviews, edited clips, and synthetic deepfakes
- VSR validated using cut-heavy videos
- Biological constraints tested via simulated blink anomalies
- Manual and automated validation using forensic logs

---

## 🚀 Novelty of the Project
- First system to **separate “edited” from “fake” using visibility-aware logic**
- Introduces **hard biological constraints** into deepfake verdicts
- Prevents both:
  - False positives on real content
  - False negatives on high-quality deepfakes

---

## 🏁 Conclusion
This project moves beyond surface-level deepfake detection and brings **human biological realism and real-world editing awareness** into forensic AI — making it practical, reliable, and future-proof.

---

## 📁 Tech Stack
- Python
- OpenCV
- MediaPipe
- NumPy / SciPy
- Signal Processing
- Custom Fusion Engine

---

## 📌 Use Cases
- Media forensics
- News verification
- Legal evidence analysis
- Social media misinformation detection
- Academic research

---

## 👨‍💻 Authors
Developed as an academic and research-oriented forensic system.

