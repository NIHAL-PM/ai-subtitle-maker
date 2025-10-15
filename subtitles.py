"""
Offline Video Subtitle Generator using OpenAI Whisper
-----------------------------------------------------
Requirements:
  pip install openai-whisper moviepy torch
Usage:
  python auto_subtitles.py path/to/video.mp4
Output:
  Creates a subtitles.srt file in the same folder.
"""

import sys
import os
import whisper
import moviepy.editor as mp

def srt_time_format(seconds: float) -> str:
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds * 1000) % 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def generate_subtitles(video_path: str, model_name: str = "base"):
    # Step 1: Extract audio
    print(f"[INFO] Extracting audio from: {video_path}")
    audio_path = os.path.splitext(video_path)[0] + "_temp.wav"
    clip = mp.VideoFileClip(video_path)
    clip.audio.write_audiofile(audio_path, verbose=False, logger=None)

    # Step 2: Load Whisper model
    print(f"[INFO] Loading Whisper model: {model_name}")
    model = whisper.load_model(model_name)

    # Step 3: Transcribe audio
    print("[INFO] Transcribing audio (this may take a while)...")
    result = model.transcribe(audio_path, verbose=False)

    # Step 4: Write subtitles to .srt
    srt_path = os.path.splitext(video_path)[0] + ".srt"
    print(f"[INFO] Writing subtitles to: {srt_path}")
    with open(srt_path, "w", encoding="utf-8") as srt:
        for i, seg in enumerate(result["segments"], start=1):
            start = srt_time_format(seg["start"])
            end = srt_time_format(seg["end"])
            text = seg["text"].strip()
            srt.write(f"{i}\n{start} --> {end}\n{text}\n\n")

    # Step 5: Cleanup
    os.remove(audio_path)
    print("[DONE] Subtitles generated successfully!")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python auto_subtitles.py <video_file>")
        sys.exit(1)
    video_file = sys.argv[1]
    generate_subtitles(video_file, model_name="small")  # Change to "medium" or "large" for better accuracy
