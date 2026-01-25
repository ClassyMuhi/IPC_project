import cv2
import os
import numpy as np
import logging
from moviepy import VideoFileClip

class VideoPreprocessor:
    def __init__(self, target_fps=30):
        self.target_fps = target_fps
        self.logger = logging.getLogger(__name__)

    def process_video(self, input_path):
        """
        Prepares video for analysis:
        1. Checks FPS -> Normalizes if needed.
        2. Extracts Audio.
        3. Returns generator for frames and path to audio.
        
        Args:
            input_path (str): Path to source video.
            
        Returns:
            dict: {
                "video_path": str (normalized or original),
                "audio_path": str,
                "fps": float,
                "frame_count": int,
                "width": int,
                "height": int,
                "is_resampled": bool
            }
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Video not found: {input_path}")

        # 1. Inspect Video
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        self.logger.info(f"Input Video: {fps} FPS, {width}x{height}, {total_frames} frames")
        
        final_video_path = input_path
        is_resampled = False

        # 2. Resample if FPS drifts significantly (> 1.0 diff)
        # We enforce 30 FPS for consistency in signal processing (windows, spectral analysis)
        if abs(fps - self.target_fps) > 1.0:
            self.logger.info(f"FPS Mismatch ({fps} vs {self.target_fps}). Resampling...")
            final_video_path = self._resample_video(input_path)
            is_resampled = True
            fps = self.target_fps # Now it is 30
        
        # 3. Extract Audio
        audio_path = self._extract_audio(final_video_path)
        
        # Get Frame Count of final file
        cap = cv2.VideoCapture(final_video_path)
        final_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        return {
            "video_path": final_video_path,
            "audio_path": audio_path,
            "fps": fps,
            "frame_count": final_frame_count,
            "width": width,
            "height": height,
            "is_resampled": is_resampled
        }

    def _resample_video(self, video_path):
        """
        Uses MoviePy to resample video to target FPS.
        Returns path to new temp file.
        """
        base, ext = os.path.splitext(video_path)
        output_path = f"{base}_normalized_{self.target_fps}fps{ext}"
        
        try:
            clip = VideoFileClip(video_path)
            # Write with higher bitrate to preserve quality
            clip.write_videofile(
                output_path, 
                fps=self.target_fps, 
                codec='libx264', 
                audio_codec='aac',
                logger=None, # Silence output
                preset='fast' # Balance speed/compression
            )
            clip.close()
            return output_path
        except Exception as e:
            self.logger.error(f"Resampling failed: {e}")
            raise

    def _extract_audio(self, video_path):
        """
        Extracts audio to separate WAV file for analysis.
        """
        base, ext = os.path.splitext(video_path)
        audio_output = f"{base}_audio.wav"
        
        try:
            clip = VideoFileClip(video_path)
            if clip.audio is None:
                self.logger.warning("No audio track found in video.")
                return None
                
            clip.audio.write_audiofile(
                audio_output, 
                fps=16000, # Standard for speech processing
                logger=None
            )
            clip.close()
            return audio_output
        except Exception as e:
            self.logger.error(f"Audio extraction failed: {e}")
            return None

    def get_frame_generator(self, video_path):
        """
        Yields frames one by one. Input must be the path returned by process_video.
        """
        cap = cv2.VideoCapture(video_path)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
        cap.release()
