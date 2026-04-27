from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import subprocess
import os
import shutil
import sys
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
REPORT_DIR = "reports"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

def parse_verdict_card(report_path):
    card_path = os.path.join(report_path, "VERDICT_CARD.md")
    if not os.path.exists(card_path):
        return None
        
    with open(card_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    # Match various formats including bold combinations
    verdict_match = re.search(r'FINAL VERDICT:\s*\*?\**(REAL|SUSPICIOUS|FAKE)', content, re.IGNORECASE)
    score_match = re.search(r'Confidence Score:\s*(\d+)/100', content)
    reliability_match = re.search(r'Data Reliability:\s*([\d\.]+)%', content)
    risk_match = re.search(r'Top Risk Factors\n-\s*(.+)', content)
    
    verdict = verdict_match.group(1).upper() if verdict_match else "UNKNOWN"
    score = int(score_match.group(1)) if score_match else 0
    reliability = float(reliability_match.group(1)) if reliability_match else 0.0
    topRisk = risk_match.group(1) if risk_match else "None"
    
    # Parse table
    modules = []
    table_section = re.search(r'## 2\. Detailed Metrics\n[\s\S]+?(?=\n---)', content)
    if table_section:
        table_lines = table_section.group(0).strip().split('\n')
        for line in table_lines:
            if '|' in line and 'Metric' not in line and '---' not in line:
                parts = [p.strip() for p in line.split('|')[1:-1]]
                if len(parts) >= 3:
                    name, value, status_icon = parts[0], parts[1], parts[2]
                    # Sometimes emojis aren't perfectly encoded, look for patterns
                    status = "PASS" if "V" in status_icon or "✅" in status_icon or "â" in status_icon else "FAIL" if "🚨" in status_icon else "WARN"
                    color = "bg-blue-500" if "Blink" in name else "bg-purple-500" if "Correlation" in name else "bg-yellow-500" if "Lag" in name else "bg-teal-500"
                    anomalyLevel = score if status == "FAIL" else max(10, score // 3)
                    modules.append({
                        "name": name,
                        "value": value,
                        "status": status,
                        "anomalyLevel": anomalyLevel,
                        "color": color
                    })
                    
    # Fallback modules if table didn't parse correctly
    if not modules:
         modules = [
             {"name": "Engine Analysis", "value": "Completed", "status": "WARN", "anomalyLevel": score, "color": "bg-blue-500"}
         ]

    return {
        "verdict": verdict,
        "score": score,
        "reliability": reliability,
        "topRisk": topRisk,
        "modules": modules,
        "details": "Real-time engine analysis completed successfully."
    }

@app.post("/api/analyze")
async def analyze_video(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    report_dir_name = f"report_{file.filename.replace('.mp4', '')}"
    report_out = os.path.join(REPORT_DIR, report_dir_name)
    
    # Pass to deepfake detection pipeline
    try:
        # forensic_tool.py needs to be run from deepfake_detection_yolo root
        subprocess.run(
            [sys.executable, "forensic_tool.py", file_path, "--output_dir", report_out],
            check=True
        )
    except subprocess.CalledProcessError as e:
        pass # Engine might exit with 1 if issues, but maybe created report anyway
        
    data = parse_verdict_card(report_out)
    if data:
        return data
    else:
        return {"error": f"Failed to parse report in {report_out}."}

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    # Need to run uvicorn programmatically if run as python api.py
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
