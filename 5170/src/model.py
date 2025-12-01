from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Dense, Dropout, BatchNormalization, Lambda, 
                                     Conv3D, MaxPooling3D, Flatten)
from imblearn.over_sampling import RandomOverSampler
import numpy as np
import tensorflow as tf

def build_audio_model(X_train, y_train):
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_train)

    # this oversamples the minority classes
    ros = RandomOverSampler(random_state=42)
    X_resampled, y_resampled = ros.fit_resample(X_train, y_encoded)
    y_categorical = to_categorical(y_resampled)
    
    input_shape = X_resampled.shape[1:]
    num_classes = y_categorical.shape[1]
    model = Sequential([
        Dense(128, activation='relu', input_shape=input_shape),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])

    return model, (X_resampled, y_categorical), le

def oversample_videos(X, y):
    # This function oversamples videos to balance classes without augmentation
    unique_classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    
    X_resampled, y_resampled = [], []
    
    for cls, count in zip(unique_classes, counts):
        idxs = np.where(y == cls)[0]
        n_repeat = max_count // count
        remainder = max_count % count
        
        X_resampled.extend(np.repeat(X[idxs], n_repeat, axis=0))
        y_resampled.extend(np.repeat(y[idxs], n_repeat, axis=0))
        
        if remainder > 0:
            X_resampled.extend(X[idxs[:remainder]])
            y_resampled.extend(y[idxs[:remainder]])
    
    X_resampled = np.array(X_resampled)
    y_resampled = np.array(y_resampled)
    
    # this shuffles the dataset
    perm = np.random.permutation(len(y_resampled))
    return X_resampled[perm], y_resampled[perm]

def augment_video(video, noise_level=0.01, flip_prob=0.5, brightness=0.1):
    # Apply simple augmentations to a video clip
    video = video + np.random.normal(0, noise_level, video.shape).astype(np.float32)
    if np.random.rand() < flip_prob:
        video = np.flip(video, axis=2)
    factor = 1 + np.random.uniform(-brightness, brightness)
    video = np.clip(video * factor, 0, 1)
    return video

def oversample_videos_with_augmentation(X, y):
    # Duplicate and augment videos to balance classes
    unique_classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    
    X_resampled, y_resampled = [], []
    
    for cls, count in zip(unique_classes, counts):
        idxs = np.where(y == cls)[0]
        n_repeat = max_count // count
        remainder = max_count % count
        
        # Repeat sequences with augmentation
        for _ in range(n_repeat):
            for i in idxs:
                X_resampled.append(augment_video(X[i]))
                y_resampled.append(y[i])
        
        for i in idxs[:remainder]:
            X_resampled.append(augment_video(X[i]))
            y_resampled.append(y[i])
    
    X_resampled = np.array(X_resampled, dtype=np.float32)
    y_resampled = np.array(y_resampled, dtype=np.int32)
    
    perm = np.random.permutation(len(y_resampled))
    return X_resampled[perm], y_resampled[perm]

def build_video_model(X_train_v, y_train_v):
    y_encoded = np.argmax(y_train_v, axis=1)

    X_balanced, y_balanced = oversample_videos_with_augmentation(X_train_v, y_encoded)

    num_classes = len(np.unique(y_balanced))
    y_balanced = to_categorical(y_balanced, num_classes)

    input_shape = X_balanced.shape[1:]
    model = Sequential([
        Conv3D(32, (3,3,3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling3D((2,2,2)),

        Conv3D(64, (3,3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2,2,2)),

        Conv3D(128, (3,3,3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2,2,2)),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])

    return model, X_balanced, y_balanced
