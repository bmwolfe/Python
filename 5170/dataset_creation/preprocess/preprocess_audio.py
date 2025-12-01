import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

AUDIO_DIR = "dataset_creation/raw/audio"
OUTPUT_FEATURES = "dataset_creation/processed/audio_features.npy"
OUTPUT_LABELS = "dataset_creation/processed/audio_labels.npy"
SUMMARY_PATH = "dataset_creation/summaries/clip_summary_all.csv"

N_MFCC = 13

def extract_features(file_path, sr=22050, n_mfcc=13):
    # This function extracts MFCCs and loudness features from an audio file
    y, sr = librosa.load(file_path, sr=sr)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)

    # Loudness features
    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))

    # Create combined feature vector
    combined = np.hstack([mfcc_mean, rms, zcr, spectral_centroid])
    return combined

def preprocess_audio():
    # This function processes audio clips to extract features and save them along with labels
    df = pd.read_csv(SUMMARY_PATH)
    features = []
    labels = []

    print(f"Processing {len(df)} clips.")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        clip_base = os.path.splitext(row["clip_name"])[0]
        audio_path = os.path.join(AUDIO_DIR, clip_base + ".wav")

        if os.path.exists(audio_path):
            feat = extract_features(
                audio_path,
                n_mfcc=N_MFCC
            )
            features.append(feat)
            labels.append(row["volume_label"])

    # convert to numpy arrays
    features = np.array(features)
    labels = np.array(labels)

    # save features and labels
    np.save(OUTPUT_FEATURES, features)
    np.save(OUTPUT_LABELS, labels)

    print(f"Saved features to {OUTPUT_FEATURES}")
    print(f"Saved labels to {OUTPUT_LABELS}")
    print("Feature shape:", features.shape)

    # Save clips names corresponding to processed features
    processed_clip_names = [row["clip_name"] for _, row in df.iterrows() if os.path.exists(os.path.join(AUDIO_DIR, os.path.splitext(row["clip_name"])[0] + ".wav"))]
    OUTPUT_CLIP_NAMES = os.path.join(os.path.dirname(OUTPUT_FEATURES), "audio_clip_names.npy")
    np.save(OUTPUT_CLIP_NAMES, np.array(processed_clip_names))
    print(f"Saved clip names to {OUTPUT_CLIP_NAMES}")

if __name__ == "__main__":
    preprocess_audio()