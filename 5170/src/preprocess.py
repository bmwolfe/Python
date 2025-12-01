import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../dataset_creation/preprocess")))
from preprocess_audio import preprocess_audio
from preprocess_video import preprocess_video_parallel
from preprocess_sessions import process_sessions

def preprocess_data():
    # This function preprocesses data for training and testing
    preprocess_audio()
    preprocess_video_parallel()
    process_sessions()

if __name__ == "__main__":
    preprocess_data()