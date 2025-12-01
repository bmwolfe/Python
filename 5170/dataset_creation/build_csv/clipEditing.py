import os
import cv2
import subprocess

def generate_clips():
    # This code will take each session and split them into 5 second clips 
    # and 5 second audio files and save them
    input_dir = "dataset_creation/sessions"
    output_dir = "dataset_creation/raw/clips"
    audio_output_dir = "dataset_creation/raw/audio"
    clip_duration = 5

    for session in sorted(os.listdir(input_dir)):
        if not session.lower().endswith(('.mp4', '.MOV')):
            continue

        input_video = os.path.join(input_dir, session)
        basename = os.path.basename(input_video)

        clip_num = ''.join(filter(str.isdigit, os.path.splitext(basename)[0]))
        if not clip_num:
            continue

        clip_prefix = f"clip{clip_num}"

        cap = cv2.VideoCapture(input_video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_duration = total_frames / fps

        clip_count = 1
        current_time = 0

        # generate 5 second clips until there is less than 5 seconds left in the session
        while current_time < video_duration - clip_duration:
            start_frame = int(current_time * fps)
            end_frame = int((current_time + clip_duration) * fps)

            # temp video file without audio
            video_clip = os.path.join(output_dir, f"{clip_prefix}{clip_count:03d}_video.mp4")
            final_clip = os.path.join(output_dir, f"{clip_prefix}{clip_count:03d}.mp4")

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_clip, fourcc, fps,
                                (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 
                                 int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            )

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for f in range(start_frame, end_frame):
                ret, frame = cap.read()
                if not ret:
                    break
                out.write(frame)

            out.release()

            # Add audio back to the video clip
            start_time = start_frame / fps
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start_time),
                "-t", str(clip_duration),
                "-i", input_video,
                "-i", video_clip,
                "-c:v", "copy",
                "-c:a", "aac",
                "-map", "1:v:0",
                "-map", "0:a:0",
                "-shortest",
                final_clip
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.remove(video_clip)

            # generate raw audio for audio model in the form of .wav files
            os.makedirs(audio_output_dir, exist_ok=True)
            audio_clip = os.path.join(audio_output_dir, f"{clip_prefix}{clip_count:03d}.wav")

            cmd_audio = [
                "ffmpeg", "-y",
                "-ss", str(start_time),
                "-t", str(clip_duration),
                "-i", input_video,
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", "44100", 
                "-ac", "1",
                audio_clip
            ]
            subprocess.run(cmd_audio, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


            clip_count += 1
            current_time = end_frame / fps

        cap.release()
        print(f"Generated {clip_count - 1} 5 second clips from {input_video}")

if __name__ == "__main__":
    generate_clips()