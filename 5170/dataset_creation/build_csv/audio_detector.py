import os
import librosa
import numpy as np
import pandas as pd

CLIPS_DIR = "dataset_creation/raw/audio"
CSV_PATH = "dataset_creation/summaries/clip_summary_all.csv"

# This script also had a lot of AI help since it was made for dataset creation, not model development

def classify_volume():
    # this code will get the loudness levels of each audio clip and classify them into quiet, moderate, or loud
    clip_files = [f for f in os.listdir(CLIPS_DIR) if f.endswith(".wav")]

    loudness_data = []

    for clip in clip_files:
        clip_path = os.path.join(CLIPS_DIR, clip)
        try:
            # Load audio only via librosa
            y, sr = librosa.load(clip_path, sr=None)

            # Compute RMS and convert to dB
            rms = librosa.feature.rms(y=y)
            mean_db = 20 * np.log10(np.mean(rms))

            loudness_data.append((clip, mean_db))
        except Exception as e:
            print(f"Skipped {clip}: {e}")

    if not loudness_data:
        print("No audio data found.")
        return

    df = pd.DataFrame(loudness_data, columns=["clip_name", "mean_db"])

    # Filter out silent clips before computing thresholds
    valid_df = df[df["mean_db"] > -50]

    # Determine thresholds based on the dB distribution
    if len(valid_df) < 3:
        print("Not enough non-silent clips for thresholds.")
        q1, q2 = -40, -25 
    else:
        q1 = np.percentile(valid_df["mean_db"], 33)
        q2 = np.percentile(valid_df["mean_db"], 66)

    print(f"Loudness thresholds — Quiet < {q1:.2f} dB, Moderate < {q2:.2f} dB, Loud ≥ {q2:.2f} dB")

    # This function assigns labels based on thresholds
    def get_label(db):
        if db < q1:
            return "quiet"
        elif db < q2:
            return "moderate"
        else:
            return "loud"

    df["volume_label"] = df["mean_db"].apply(get_label)

    df["clip_name"] = df["clip_name"].str.replace(".wav", ".mp4")

    # Merge with existing csv if it exists
    if os.path.exists(CSV_PATH):
        summary_df = pd.read_csv(CSV_PATH)
        merged_df = pd.merge(summary_df, df[["clip_name", "mean_db", "volume_label"]], on="clip_name", how="left")
    else:
        merged_df = df

    # Save updated csv
    merged_df.to_csv(CSV_PATH, index=False)
    print(f"Updated CSV saved to {CSV_PATH}")
    print(merged_df.head(10))

if __name__ == "__main__":
    classify_volume()