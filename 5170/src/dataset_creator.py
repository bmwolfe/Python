import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../dataset_creation/build_csv")))
from clipEditing import generate_clips
from slouch_detector import classify_video
from audio_detector import classify_volume
# from sampling import create_manual_review_csv <- this was for testing automation only
from health import determine_clip_health

DATASET_PATH = "dataset_creation/summaries/clip_summary_all.csv"

def build_dataset():
    # This function builds the dataset by generating clips, 
    # classifying them, and creating a review CSV
    generate_clips()
    classify_video()
    classify_volume()
    determine_clip_health()

if __name__ == "__main__":
    build_dataset()