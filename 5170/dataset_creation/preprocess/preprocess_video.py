import os
import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

VIDEO_DIR = "dataset_creation/raw/clips"
SUMMARY_PATH = "dataset_creation/summaries/clip_summary_all.csv"
OUTPUT_FEATURES = "dataset_creation/processed/video_features.npy"
OUTPUT_LABELS = "dataset_creation/processed/video_labels.npy"

def process_single_video(video_path, label, num_frames=16, target_size=(128, 128)):
    # This function processes a single video and extracts frames
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < num_frames:
        cap.release()
        return None

    frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
    frames = []

    # Extract frames at specified indices
    for i in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            break
        if i in frame_indices:
            frame = cv2.resize(frame, target_size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame.astype("float32") / 255.0
            frames.append(frame)
    cap.release()

    if len(frames) == num_frames:
        return np.array(frames), label
    return None

# AI helped me parallelize this process
def preprocess_video_parallel(num_frames=16, target_size=(128, 128), max_workers=6):
    # This function preprocesses videos in parallel and saves features and labels
    df = pd.read_csv(SUMMARY_PATH)
    df = df[["clip_name", "dominant_label"]].dropna()

    video_paths = [os.path.join(VIDEO_DIR, row["clip_name"]) for _, row in df.iterrows()]
    labels = [row["dominant_label"] for _, row in df.iterrows()]

    results = []

    # Process the videos in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_single_video, path, label, num_frames, target_size)
            for path, label in zip(video_paths, labels)
        ]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing videos"):
            result = future.result()
            if result is not None:
                results.append(result)

    # if no videos were processed successfully stop early
    if not results:
        print("No videos processed successfully.")
        return

    features, labels = zip(*results)
    features = np.array(features)

    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)
    labels_onehot = to_categorical(labels_encoded)

    os.makedirs(os.path.dirname(OUTPUT_FEATURES), exist_ok=True)
    np.save(OUTPUT_FEATURES, features)
    np.save(OUTPUT_LABELS, labels_onehot)

    print(f"\nSaved {features.shape[0]} video samples, each with {features.shape[1]} frames of size {features.shape[2:]}")
    print(f"Labels: {list(le.classes_)}")

    # Save clip names in the same order as features
    processed_clip_names = [row["clip_name"] for (_, row), (feat, _) in zip(df.iterrows(), results)]
    OUTPUT_CLIP_NAMES = os.path.join(os.path.dirname(OUTPUT_FEATURES), "video_clip_names.npy")
    np.save(OUTPUT_CLIP_NAMES, np.array(processed_clip_names))
    print(f"Saved clip names to {OUTPUT_CLIP_NAMES}")

if __name__ == "__main__":
    preprocess_video_parallel()