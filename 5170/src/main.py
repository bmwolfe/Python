import dataset_creator
import preprocess
import train
import testing
import numpy as np
from tensorflow.keras.models import load_model
import joblib

def get_data():
    # Load models
    audio_model = load_model("checkpoints/audio_model.keras")
    video_model = load_model("checkpoints/video_model.keras")
    multimodal_model = joblib.load("checkpoints/decision_tree_health_model.joblib")

    # Load test data
    X_test_a = np.load("checkpoints/X_test_audio.npy")
    y_test_a = np.load("checkpoints/y_test_audio.npy")
    X_test_v = np.load("checkpoints/X_test_video.npy")
    y_test_v = np.load("checkpoints/y_test_video.npy")
    test_clip_names = np.load("checkpoints/test_clip_names.npy", allow_pickle=True)

    # Load label encoder
    le = joblib.load("checkpoints/audio_label_encoder.joblib")

    return {
        "models": {
            "audio": audio_model,
            "video": video_model,
            "multimodal": multimodal_model
        },
        "histories": {
            "audio": None,
            "video": None,
            "multimodal": None
        },
        "test_data": {
            "audio": (X_test_a, y_test_a),
            "video": (X_test_v, y_test_v),
            "clip_names": test_clip_names
        },
        "encoder": le
    }



def main():
    # Step 1: Build the dataset
    # dataset_creator.build_dataset() # Uncomment if you want to rebuild the dataset

    # Step 2: Preprocess the data
    # preprocess.preprocess_data() # Uncomment if you want to re-preprocess the data to generate the 5 second clips

    # Step 3: Train models
    # d = train.train() # Uncomment to retrain models

    # Step 3 (alternative): Load existing models and data
    d = get_data() # Uncomment to load existing models and data

    # Step 4: Test models  
    testing.test_models(d)

if __name__ == "__main__":
    main()