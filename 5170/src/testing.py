import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import joblib
import pandas as pd


def test_audio_model(X_test, y_test, le):
    model = load_model("checkpoints/audio_model.keras")
    
    if y_test.ndim == 2:
        y_true = np.argmax(y_test, axis=1)
    else:
        y_true = y_test

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    report = classification_report(y_true, y_pred, target_names=le.classes_)
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Audio Classification Confusion Matrix")
    plt.show()

    return y_pred

def test_video_model(X_test_video, y_test_video):
    video_model = load_model("checkpoints/video_model.keras")

    y_true = np.argmax(y_test_video, axis=1)

    y_pred_probs = video_model.predict(X_test_video)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # unique, counts = np.unique(y_pred, return_counts=True)
    # print("Predicted class counts:", dict(zip(unique, counts)))

    # unique, counts = np.unique(np.argmax(y_test_video, axis=1), return_counts=True)
    # print("True class counts:", dict(zip(unique, counts)))

    class_names = ["upright", "minor_slouch", "major_slouch"]

    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Video Classification Confusion Matrix")
    plt.show()

    return y_pred

def test_final_model(audio_pred, video_pred, clip_names):
    X_session = np.column_stack((video_pred, audio_pred))

    clf = joblib.load("checkpoints/decision_tree_health_model.joblib")

    y_pred = clf.predict(X_session)

    session_csv_path = "dataset_creation/summaries/session_summary.csv"

    session_csv = pd.read_csv(session_csv_path)
    
    clip_names_csv = session_csv['session'].values
    video_pred_csv = session_csv['dominant_num'].values
    audio_pred_csv = session_csv['volume_num'].values

    X_csv = np.column_stack((video_pred_csv, audio_pred_csv))
    y_pred_csv = clf.predict(X_csv)

    df_csv = pd.DataFrame({
        "session": clip_names_csv,
        "dominant_num": video_pred_csv,
        "volume_num": audio_pred_csv,
        "predicted_health": y_pred_csv
    })

    for i, row in df_csv.iterrows():
        print(f"Session: {row['session']}")
        print(f"  Predicted Health: {row['predicted_health']}")
        if row['volume_num'] < 1:
            print("  Audio          : quiet and balanced")
        elif row['volume_num'] < 2:
            print("  Audio          : moderate volume")
        else:
            print("  Audio          : too loud !!!")
        if row['dominant_num'] < 1:
            print("  Posture        : good posture")
        elif row['dominant_num'] < 2:
            print("  Posture        : minor slouching present but acceptable")
        else:
            print("  Posture        : slouching needs improvement !!!")
        print("-" * 50)

def test_models(d):
    test_data = d['test_data']
    encoder = d['encoder']
    audio_x_test, audio_y_test = test_data['audio']
    video_x_test, video_y_test = test_data['video']
    clip_names = test_data['clip_names']
    audio_pred = test_audio_model(audio_x_test, audio_y_test, encoder)
    video_pred = test_video_model(video_x_test, video_y_test)
    test_final_model(audio_pred, video_pred, clip_names)
