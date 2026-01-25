import os
from datetime import datetime

class ForensicReporter:
    def __init__(self, output_dir):
        self.output_dir = output_dir

    def generate_report(self, video_name, fusion_result, reliability_data, metadata):
        """
        Generates a human-readable Markdown Summary.
        """
        path = os.path.join(self.output_dir, "VERDICT_CARD.md")
        
        verdict = fusion_result["verdict"]
        score = fusion_result["final_score"]
        
        # Icon / Color
        if verdict == "FAKE":
            icon = "🔴"
        elif verdict == "SUSPICIOUS":
            icon = "🟡"
        else:
            icon = "🟢"
            
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# {icon} FORENSIC ANALYSIS REPORT\n\n")
            f.write(f"**Target Video**: `{video_name}`\n")
            f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## 1. Executive Summary\n")
            f.write(f"### **FINAL VERDICT: {verdict}**\n")
            f.write(f"### **Confidence Score: {score}/100** (Higher = More likely Fake)\n\n")
            
            f.write("### 🚩 Top Risk Factors\n")
            if fusion_result["reasons"]:
                for reason in fusion_result["reasons"]:
                    f.write(f"- {reason}\n")
            else:
                f.write("- No significant anomalies detected.\n")
            
            f.write("\n---\n")
            f.write("## 2. Detailed Metrics\n")
            breakdown = fusion_result["breakdown"]
            f.write("| Metric | Value | Status |\n")
            f.write("| :--- | :--- | :--- |\n")
            f.write(f"| Blink Rate | {breakdown['blink_rate']:.1f} / min | {'⚠️' if breakdown['blink_score'] > 0 else '✅'} |\n")
            f.write(f"| AV Correlation | {breakdown['av_correlation']:.2f} | {'⚠️' if breakdown['sync_score'] > 0 else '✅'} |\n")
            f.write(f"| AV Lag | {breakdown['av_lag']} frames | {'⚠️' if abs(breakdown['av_lag']) > 2 else '✅'} |\n")
            f.write(f"| Skin Texture | Score {breakdown['texture_score']} (Var: {breakdown['texture_var']:.1f}) | {'⚠️' if breakdown['texture_score'] > 50 else '✅'} |\n")
            
            f.write(f"\n**Data Reliability**: {reliability_data['percent_reliable']*100:.1f}%\n")
            if reliability_data['percent_reliable'] < 0.5:
                f.write("> ⚠️ **WARNING**: High head motion or poor lighting detected. Results may be less accurate.\n")
                
            f.write("\n---\n")
            f.write("## 3. Evidence\n")
            f.write("### Signal Analysis\n")
            f.write("![Signals](signal_analysis.png)\n\n")
            f.write("### Correlation Check\n")
            f.write("![Correlation](correlation_analysis.png)\n")
