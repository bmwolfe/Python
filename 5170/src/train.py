import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from model import build_audio_model, build_video_model
import numpy as np
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from sklearn.utils import shuffle
from sklearn.model_selection import GroupShuffleSplit
import joblib

EPOCHS = 20
BATCH_SIZE = 16
MODEL_SAVE_PATH = "checkpoints"

def train_audio_model(X_train_audio, y_train_audio, X_val_audio, y_val_audio, X_test_audio, y_test_audio):
    model, (X_train, y_train_cat), le = build_audio_model(X_train_audio, y_train_audio)

    model.summary()

    y_val_cat = to_categorical(le.transform(y_val_audio))
    y_test_cat = to_categorical(le.transform(y_test_audio))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint("checkpoints/audio_model.keras", save_best_only=True, monitor="val_loss", verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)
    ]

    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_val_audio, y_val_cat),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(X_test_audio, y_test_cat, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")

    print(f"Best audio model saved to {MODEL_SAVE_PATH}")
    return model, history, (X_test_audio, y_test_cat), le

def train_video_model(X_train_video, y_train_video, X_val_video, y_val_video, X_test_video, y_test_video):
    overfit_small=True

    video_model, X_balanced, y_balanced = build_video_model(X_train_video, y_train_video)
   
    video_model.summary()

    X_train, y_train = shuffle(X_balanced, y_balanced, random_state=42)
    X_val = X_val_video
    y_val = y_val_video
    if overfit_small:
        subset_size = min(1800, len(X_train))
        X_train, y_train = X_train[:subset_size], y_train[:subset_size]
        X_val, y_val = X_val[:subset_size], y_val[:subset_size]

    video_model.compile(
        optimizer = Adam(learning_rate=.0003),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        ModelCheckpoint("checkpoints/video_model.keras", save_best_only=True, monitor="val_loss", verbose=1),
        #! EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1), <- this caused my model to perform worse
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)
    ]

    video_history = video_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=callbacks
    )

    test_loss, test_acc = video_model.evaluate(X_test_video, y_test_video, verbose=0)
    print(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")

    print(f"Best video model saved to {MODEL_SAVE_PATH}")
    return video_model, video_history, (X_test_video, y_test_video)

def train_final_classifier():
    session_csv = "dataset_creation/summaries/clip_summary_all_health.csv"
    df = pd.read_csv(session_csv)

    posture_mapping = {"upright": 0, "minor_slouch": 1, "major_slouch": 2}
    df['dominant_num'] = df['dominant_label'].map(posture_mapping)

    volume_mapping = {"quiet": 0, "moderate": 1, "loud": 2}
    df['volume_num'] = df['volume_label'].map(volume_mapping)

    feature_cols = [
        "dominant_num",
        "volume_num"
    ]
    X = df[feature_cols].values
    y = df['health_level'].values

    gss = GroupShuffleSplit(test_size=0.3, n_splits=1, random_state=42)
    train_idx, test_idx = next(gss.split(df, df['health_level'], groups=df['clip_name']))

    df_train = df.iloc[train_idx]
    df_test = df.iloc[test_idx]

    X_train = df_train[feature_cols].values
    X_test = df_test[feature_cols].values
    y_train = df_train['health_level'].values
    y_test = df_test['health_level'].values

    X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e5, neginf=-1e5)
    X_test  = np.nan_to_num(X_test, nan=0.0, posinf=1e5, neginf=-1e5)

    clf = DecisionTreeClassifier(random_state=42)
    tree_history = clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("Decision Tree Classification Report (Test Set):")
    print(classification_report(y_test, y_pred))

    labels = ['healthy', 'unhealthy']
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Decision Tree Confusion Matrix (Test Set)")
    plt.show()

    print("Total clips:", len(df))
    print("df_train session counts:\n", df_train['clip_name'].value_counts())
    print("Train label counts:\n", df_train['health_level'].value_counts())
    print("Test label counts:\n", df_test['health_level'].value_counts())
    print("X_test shape:", X_test.shape)

    for i, row in df_test.iterrows():
        print(f"Session: {row['clip_name']}")
        print(f"  Overall Health : {row['health_level'].capitalize()}")
        print(f"  Audio          : {row['audio_assessment']}{' !!!' if 'too' in row['audio_assessment'] else ''}")
        print(f"  Posture        : {row['posture_assessment']}{' !!!' if 'improvement' in row['posture_assessment'] else ''}")
        print("-" * 50)

    joblib.dump(clf, "checkpoints/decision_tree_health_model.joblib")
    print("Decision Tree model saved to checkpoints/decision_tree_health_model.joblib")

    return clf, tree_history

def train():
    X_audio = np.load("dataset_creation/processed/audio_features.npy")
    y_audio = np.load("dataset_creation/processed/audio_labels.npy")
    clip_names_audio = np.load("dataset_creation/processed/audio_clip_names.npy", allow_pickle=True)

    X_video = np.load("dataset_creation/processed/video_features.npy")
    y_video = np.load("dataset_creation/processed/video_labels.npy")
    clip_names_video = np.load("dataset_creation/processed/video_clip_names.npy", allow_pickle=True)

    common_clips = np.intersect1d(clip_names_audio, clip_names_video)

    df = pd.DataFrame({"clip": common_clips})

    audio_map = {c: y for c, y in zip(clip_names_audio, y_audio)}
    video_map = {c: y for c, y in zip(clip_names_video, y_video)}

    df["y_audio"] = df["clip"].map(audio_map)
    df["y_video"] = df["clip"].map(video_map)

    missing_audio = df["y_audio"].isna().sum()
    missing_video = df["y_video"].isna().sum()
    if missing_audio or missing_video:
        raise ValueError(f"Missing labels: audio={missing_audio}, video={missing_video}")

    train_clips, temp_clips = train_test_split(
        df["clip"],
        test_size=0.3,
        stratify=df["y_audio"],  
        random_state=42
    )

    val_clips, test_clips = train_test_split(
        temp_clips,
        test_size=0.5,
        stratify=df.loc[df["clip"].isin(temp_clips), "y_audio"],
        random_state=42
    )

    def select_by_clip(X, y, clip_names, selected_clips):
        # This function selects samples from X and y where the clip name is in selected_clips
        # This aids in splitting the dataset based on clip names
        clip_names = np.array([str(c).strip() for c in clip_names])
        selected_clips = set(str(c).strip() for c in selected_clips)
        idx = [i for i, c in enumerate(clip_names) if c in selected_clips]
        return X[idx], y[idx], clip_names[idx]

    X_train_audio, y_train_audio, _ = select_by_clip(X_audio, y_audio, clip_names_audio, train_clips)

    X_train_video, y_train_video, _ = select_by_clip(X_video, y_video, clip_names_video, train_clips)

    X_val_audio, y_val_audio, _ = select_by_clip(X_audio, y_audio, clip_names_audio, val_clips)
    X_val_video, y_val_video, _ = select_by_clip(X_video, y_video, clip_names_video, val_clips)

    X_test_audio, y_test_audio, test_names_audio = select_by_clip(
        X_audio, y_audio, clip_names_audio, test_clips
    )

    X_test_video, y_test_video, test_names_video = select_by_clip(
        X_video, y_video, clip_names_video, test_clips
    )

    test_clip_names = test_names_audio

    audio_model, audio_history, (X_test_a, y_test_a), le = train_audio_model(X_train_audio, y_train_audio, X_val_audio, y_val_audio, X_test_audio, y_test_audio)
    video_model, video_history, (X_test_v, y_test_v) = train_video_model(X_train_video, y_train_video, X_val_video, y_val_video, X_test_video, y_test_video)
    multimodal_model, multimodal_history = train_final_classifier()

    np.save("checkpoints/X_test_audio.npy", X_test_a)
    np.save("checkpoints/y_test_audio.npy", y_test_a)
    np.save("checkpoints/X_test_video.npy", X_test_v)
    np.save("checkpoints/y_test_video.npy", y_test_v)
    np.save("checkpoints/test_clip_names.npy", test_clip_names)

    joblib.dump(le, "checkpoints/audio_label_encoder.joblib")

    return {
        "models": {
            "audio": audio_model,
            "video": video_model,
            "multimodal": multimodal_model
        },
        "histories": {
            "audio": audio_history,
            "video": video_history,
            "multimodal": multimodal_history
        },
        "test_data": {
            "audio": (X_test_a, y_test_a),
            "video": (X_test_v, y_test_v),
            "clip_names": test_clip_names
        },
        "encoder": le
    }

if __name__ == "__main__":
    train()
