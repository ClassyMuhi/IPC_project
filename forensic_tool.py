import argparse
import sys
import os
import cv2
import logging
import time
import numpy as np
from moviepy import VideoFileClip

# Modules
from core.preprocessing import VideoPreprocessor
from core.face_tracking import FaceTracker
from core.fusion import FusionEngine
from analysis.eyes import EyeAnalysis
from analysis.lips import LipAnalysis
from analysis.audio import AudioAnalysis
from analysis.sync import SyncAnalysis
from analysis.texture import TextureAnalysis
from visualization.plotter import SignalPlotter
from visualization.reporter import ForensicReporter
from visualization.overlay import ForensicOverlay

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("ForensicTool")

def main():
    parser = argparse.ArgumentParser(description="Deepfake Forensic Analysis Tool")
    parser.add_argument("video_path", help="Path to the input video file")
    parser.add_argument("--output_dir", default="report_output", help="Directory to save artifacts")
    parser.add_argument("--target_fps", type=int, default=30, help="Target FPS for analysis")
    
    args = parser.parse_args()
    
    # 0. Output Setup
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    logger.info("=== STEP 1: PREPROCESSING ===")
    preprocessor = VideoPreprocessor(target_fps=args.target_fps)
    try:
        data = preprocessor.process_video(args.video_path)
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return

    video_path = data["video_path"]
    audio_path = data["audio_path"]
    final_fps = data["fps"]
    
    # 1. Initialization
    tracker = FaceTracker()
    eye_ana = EyeAnalysis()
    lip_ana = LipAnalysis()
    audio_ana = AudioAnalysis()
    sync_ana = SyncAnalysis(fps=final_fps)
    texture_ana = TextureAnalysis()
    fusion = FusionEngine()
    
    # Data Storage
    timeline_data = [] 
    ear_signal = []
    mar_signal = []
    texture_scores = []
    texture_vars = []
    
    # 2. ANALYSIS PASS (Frame Processing)
    logger.info("=== STEP 2: VIDEO ANALYSIS (PASS 1) ===")
    frame_gen = preprocessor.get_frame_generator(video_path)
    frame_idx = 0
    total_frames = data["frame_count"]
    
    reliable_frames_count = 0
    
    start_time = time.time()
    
    for frame in frame_gen:
        if frame is None: break
        
        # Tracking
        track_result = tracker.process_frame(frame)
        
        # Base Data
        frame_data = {
            "idx": frame_idx,
            "face_detected": track_result["face_detected"],
            "reliable": False,
            "ear": 0.0,
            "mar": 0.0,
            "pose": track_result.get("pose", {"pitch":0, "yaw":0})
        }
        
        if track_result["face_detected"]:
            landmarks = track_result["landmarks"]
            pose = track_result["pose"]
            frame_data["bbox"] = track_result["bbox"]
            frame_data["landmarks"] = landmarks # Store for Pass 2 (Drawing)
            
            # Gating Logic
            # Relaxed threshold to 45 deg to avoid strict rejection on test videos
            is_extreme_pose = abs(pose["pitch"]) > 45 or abs(pose["yaw"]) > 45
            
            if not is_extreme_pose:
                frame_data["reliable"] = True
                reliable_frames_count += 1
            elif frame_idx % 30 == 0:
                 logger.warning(f"Extreme Pose Detected: P{pose['pitch']:.1f}, Y{pose['yaw']:.1f}")
            
            # Signal Extraction
            # We compute even if unreliable, but Fusion can choose to ignore later
            ear_dict = eye_ana.calculate_ear(landmarks)
            mar_val = lip_ana.calculate_mar(landmarks)
            
            # Texture
            tex_score, tex_var = texture_ana.analyze_texture(frame, frame_data["bbox"])
            
            frame_data["ear"] = ear_dict["avg"]
            frame_data["mar"] = mar_val
            frame_data["tex_score"] = tex_score # 0-1
            frame_data["tex_var"] = tex_var
            
            # Aggregate for final stats (only use reliable for avg)
            # Actually we can collect all and filter later, or just append
            if frame_data["reliable"]:
                texture_scores.append(tex_score)
                texture_vars.append(tex_var)
            
        timeline_data.append(frame_data)
        ear_signal.append(frame_data["ear"])
        mar_signal.append(frame_data["mar"])
        
        if frame_idx % 30 == 0:
            sys.stdout.write(f"\rAnalysing: {frame_idx}/{total_frames}")
            sys.stdout.flush()
        frame_idx += 1
        
    print()
    logger.info(f"Analysis complete. {len(timeline_data)} frames.")
    
    # 3. SIGNAL PROCESSING
    logger.info("=== STEP 3: SIGNAL PROCESSING & FUSION ===")
    
    # Audio
    audio_energy = audio_ana.extract_energy(audio_path, final_fps)
    if audio_energy is None:
        audio_energy = np.zeros(len(mar_signal))
    
    # Blinks (Temporal)
    # Filter unreliable frames? For blinks, we might want continuous signal.
    # We'll use raw signal but the Fusion engine knows reliability score.
    blink_data = eye_ana.detect_blinks(ear_signal, final_fps)
    
    # Sync (Temporal)
    sync_data = sync_ana.analyze_sync(mar_signal, audio_energy)
    
    # --- VSR (Visible Speech Ratio) Calculation ---
    # Threshold for "speech active" based on normalized audio energy
    SPEECH_ENERGY_THRESHOLD = 0.15
    
    speech_active_count = 0
    face_visible_and_speech_count = 0
    
    for i, f_data in enumerate(timeline_data):
        # Check if audio is active at this frame
        audio_val = audio_energy[i] if i < len(audio_energy) else 0
        is_speech_active = audio_val > SPEECH_ENERGY_THRESHOLD
        
        if is_speech_active:
            speech_active_count += 1
            # Check if face was reliably visible at this frame
            if f_data.get("reliable", False):
                face_visible_and_speech_count += 1
    
    # Calculate VSR
    if speech_active_count > 0:
        visible_speech_ratio = face_visible_and_speech_count / speech_active_count
    else:
        # No speech detected, VSR is undefined; treat as 1.0 (no penalty)
        visible_speech_ratio = 1.0
    
    logger.info(f"VSR: {visible_speech_ratio:.2f} (Face+Speech: {face_visible_and_speech_count}, Speech: {speech_active_count})")
    
    # Graded Sync Logic
    sync_weight = 1.0
    sync_status_label = "Valid"
    
    if visible_speech_ratio >= 0.6:
        sync_weight = 1.0
        sync_status_label = "Valid"
    elif visible_speech_ratio >= 0.3:
        sync_weight = 0.5
        sync_status_label = "Partial"
        logger.warning(f"Partial VSR ({visible_speech_ratio:.2f}) - Down-weighting sync contribution")
    else:
        sync_weight = 0.0
        sync_status_label = "Not Applicable"
        logger.warning(f"Low VSR ({visible_speech_ratio:.2f}) - Sync Analysis Ignored (Likely Edited Content)")
        # Force sync data to neutral/safe state just in case, but Fusion will use weight=0
        sync_data["is_synced"] = True # Neutral
        sync_data["max_corr"] = 0.0
    
    vsr_data = {
        "visible_speech_ratio": visible_speech_ratio,
        "sync_weight": sync_weight,
        "sync_status_label": sync_status_label
    }
    
    # Reliability
    percent_reliable = reliable_frames_count / len(timeline_data) if len(timeline_data) > 0 else 0
    rel_data = {
        "total_frames": len(timeline_data),
        "percent_reliable": percent_reliable
    }
    
    # Texture Stats (Average over reliable frames)
    # If no reliable frames, use 0
    mean_tex_score = np.mean(texture_scores) if texture_scores else 0.0
    mean_tex_var = np.mean(texture_vars) if texture_vars else 0.0
    
    tex_data = {
        "mean_score": mean_tex_score,
        "mean_variance": mean_tex_var
    }
    
    # Fusion
    fusion_result = fusion.evaluate(blink_data, sync_data, tex_data, rel_data, vsr_data)
    logger.info(f"VERDICT: {fusion_result['verdict']} (Score: {fusion_result['final_score']})")
    
    # 4. ARTIFACT GENERATION
    logger.info("=== STEP 4: GENERATING ARTIFACTS ===")
    
    try:
        # Plots
        plotter = SignalPlotter(args.output_dir)
        plotter.plot_signals(ear_signal, mar_signal, audio_energy, final_fps, blink_data["blink_indices"])
        
        # Plot correlation safely
        lags = sync_data.get("lags", [])
        corr = sync_data.get("correlation", [])
        plotter.plot_correlation(lags, corr, sync_data.get("lag_frames", 0))
        
        # Report
        reporter = ForensicReporter(args.output_dir)
        reporter.generate_report(os.path.basename(args.video_path), fusion_result, rel_data, {})
        
    except Exception as e:
        logger.error(f"Artifact generation failed: {e}", exc_info=True)

    # 4b. DATABASE SAVE
    try:
        from database import init_db, save_analysis, DEFAULT_DB
        init_db(DEFAULT_DB)

        breakdown = fusion_result.get("breakdown", {})
        analysis_data = {
            "video_name": os.path.basename(args.video_path),
            "video_path": args.video_path,
            "verdict": fusion_result["verdict"],
            "final_score": fusion_result["final_score"],
            "blink_score": breakdown.get("blink_score"),
            "blink_rate": breakdown.get("blink_rate"),
            "blink_interval_cv": breakdown.get("blink_interval_cv"),
            "sync_score": breakdown.get("sync_score"),
            "av_correlation": breakdown.get("av_correlation"),
            "av_lag": breakdown.get("av_lag"),
            "texture_score": breakdown.get("texture_score"),
            "texture_var": breakdown.get("texture_var"),
            "vsr_score": breakdown.get("vsr_score"),
            "sync_status": breakdown.get("sync_status"),
            "percent_reliable": percent_reliable,
            "reasons": fusion_result.get("reasons", []),
            "output_dir": args.output_dir,
        }
        analysis_id = save_analysis(DEFAULT_DB, analysis_data)
        logger.info(f"Result saved to database (ID: {analysis_id})")
    except Exception as e:
        logger.error(f"Database save failed: {e}", exc_info=True)

    # 5. RENDER PASS (Overlay)
    logger.info("=== STEP 5: RENDER VIDEO (PASS 2) ===")
    
    try:
        overlay = ForensicOverlay()
        
        output_video_no_audio = os.path.join(args.output_dir, "analysis_video_silent.mp4")
        
        # Prepare Writer
        cap = cv2.VideoCapture(video_path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_no_audio, fourcc, final_fps, (w, h))
        
        # Re-iterate
        render_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            if render_idx < len(timeline_data):
                f_data = timeline_data[render_idx]
                # Draw
                frame = overlay.draw_frame(frame, f_data, fusion_result, final_fps)
                
            out.write(frame)
            
            if render_idx % 30 == 0:
                sys.stdout.write(f"\rRendering: {render_idx}/{total_frames}")
                sys.stdout.flush()
            render_idx += 1
            
        cap.release()
        out.release()
        print()
        
        # Merge Audio
        logger.info("Merging Audio...")
        final_output = os.path.join(args.output_dir, "FORENSIC_OUTPUT.mp4")
        try:
            video_clip = VideoFileClip(output_video_no_audio)
            if audio_path and os.path.exists(audio_path):
                 from moviepy.audio.io.AudioFileClip import AudioFileClip
                 audio_clip = AudioFileClip(audio_path)
                 final_clip = video_clip.with_audio(audio_clip)
                 final_clip.write_videofile(final_output, codec='libx264', audio_codec='aac', logger=None)
                 video_clip.close()
                 audio_clip.close()
            else:
                 os.rename(output_video_no_audio, final_output)
                 
            # Cleanup
            if os.path.exists(output_video_no_audio):
                os.remove(output_video_no_audio)
                
        except Exception as e:
            logger.error(f"Audio merge failed: {e}")
            logger.info(f"Silent video saved at {output_video_no_audio}")
            
    except Exception as e:
        logger.error(f"Rendering failed: {e}", exc_info=True)

    logger.info(f"Done! Artifacts in: {args.output_dir}")

if __name__ == "__main__":
    main()
