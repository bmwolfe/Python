import os
import cv2
import mediapipe as mp
import math
import csv
from multiprocessing import Pool, cpu_count

# This file was created with major help from AI as it was a new concept and only
# used for dataset creation, not model development

CLIPS_DIR = "dataset_creation/raw/clips"
OUTPUT_CSV = "dataset_creation/summaries/clip_summary_all.csv"

UPRIGHT_ANGLE = 1.5
MINOR_SLOUCH_ANGLE = 6.0

FRAME_INTERVAL = 5

NUM_WORKERS = max(1, cpu_count() - 1)

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

def midpoint(p1, p2):
    # This gets the midpoints for two mediapipe landmarks
    return ((p1.x + p2.x) / 2, (p1.y + p2.y) / 2)

def compute_spine_angle(shoulder_mid, hip_mid):
    # This computes the angle of my upper body relative to vertical
    dx = hip_mid[0] - shoulder_mid[0]
    dy = shoulder_mid[1] - hip_mid[1]
    return math.degrees(math.atan2(abs(dx), abs(dy)))

def analyze_posture(clip_path):
    # Analyze one clip and return some posture stats
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        print(f"Couldn't open {clip_path}")
        return None

    frame_count = 0
    total_angle = 0.0
    upright_count = 0
    minor_count = 0
    major_count = 0

    # This runs mediapipe pose detection on the video frames
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        frame_index = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # here we skip some frames to speed up processing
            if frame_index % FRAME_INTERVAL != 0:
                frame_index += 1
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(frame_rgb)
            frame_index += 1

            # If no landmarks can be detected, skip this frame
            if not result.pose_landmarks:
                continue

            landmarks = result.pose_landmarks.landmark
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]

            shoulder_mid = midpoint(left_shoulder, right_shoulder)
            hip_mid = midpoint(left_hip, right_hip)
            angle = compute_spine_angle(shoulder_mid, hip_mid)
            total_angle += angle
            frame_count += 1

            # Classify the frame
            if angle <= UPRIGHT_ANGLE:
                upright_count += 1
                label = "upright"
            elif angle <= MINOR_SLOUCH_ANGLE:
                minor_count += 1
                label = "minor_slouch"
            else:
                major_count += 1
                label = "major_slouch"

    cap.release()
    cv2.destroyAllWindows()

    if frame_count == 0:
        return None

    # Compute the ratios for the summary csv
    upright_ratio = upright_count / frame_count
    minor_ratio = minor_count / frame_count
    major_ratio = major_count / frame_count
    avg_angle = total_angle / frame_count

    # Determine the dominant posture label for the clip
    if major_ratio >= 0.5:
        dominant_label = "major_slouch"
    elif minor_ratio >= 0.5:
        dominant_label = "minor_slouch"
    else:
        dominant_label = "upright"

    return {
        "clip_name": os.path.basename(clip_path),
        "dominant_label": dominant_label,
        "upright_ratio": round(upright_ratio, 3),
        "minor_slouch_ratio": round(minor_ratio, 3),
        "major_slouch_ratio": round(major_ratio, 3),
        "avg_angle": round(avg_angle, 2)
    }

def analyze_clip(clip):
    # Helper function for multiprocessing
    clip_path = os.path.join(CLIPS_DIR, clip)
    return analyze_posture(clip_path)

def classify_video():
    # Run the posture analysis on all clips and save to csv
    clips = [f for f in os.listdir(CLIPS_DIR) if f.endswith(".mp4")]
    if not clips:
        print("No mp4 clips found.")
        return

    print(f"Using {NUM_WORKERS} CPU cores for parallel processing")

    # Parallel processing of clips
    with Pool(NUM_WORKERS) as pool:
        results = pool.map(analyze_clip, clips)

    # Filter out the None results
    results = [r for r in results if r]

    # Save resuklts to the csv
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "clip_name", "dominant_label", "upright_ratio",
            "minor_slouch_ratio", "major_slouch_ratio", "avg_angle"
        ])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSummary CSV saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    classify_video()
