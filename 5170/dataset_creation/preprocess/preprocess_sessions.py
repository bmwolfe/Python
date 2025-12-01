import os
import pandas as pd

DATASET_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(DATASET_DIR, "summaries")
CLIP_CSV = os.path.join(OUTPUT_DIR, "clip_summary_all.csv")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "session_summary.csv")

# Feature columns for aggregation
AUDIO_LABELS = ['quiet', 'moderate', 'loud']
VIDEO_LABELS = ['upright', 'minor_slouch', 'major_slouch']

def clip_to_session(clip_name):
    # ths maps clip names to sessions
    num = ''.join(filter(str.isdigit, clip_name))
    session_idx = num[0]
    return f"session{session_idx}.mp4"

def process_sessions_from_csv():
    # This function processes the clip summary csv to create session summaries
    df_clips = pd.read_csv(CLIP_CSV)

    # Filter out the invalid volume values
    df_clips = df_clips[df_clips['mean_db'] != -float('inf')]

    # map clip_name to session
    df_clips['session'] = df_clips['clip_name'].apply(clip_to_session)

    posture_mapping = {"upright": 0, "minor_slouch": 1, "major_slouch": 2}
    df_clips['dominant_num'] = df_clips['dominant_label'].map(posture_mapping)

    # map volume_label to a number for the model
    volume_map = {'quiet': 0, 'moderate': 1, 'loud': 2}
    df_clips['volume_num'] = df_clips['volume_label'].map(volume_map)
    
    # Aggregate by session
    session_rows = []
    for session, group in df_clips.groupby('session'):
        row = {
            'session': session,
            'mean_db': group['mean_db'].mean(),
            'dominant_num': group['dominant_num'].mean(),
            'volume_num': group['volume_num'].mean(),
            'upright_ratio': group['upright_ratio'].mean(),
            'minor_slouch_ratio': group['minor_slouch_ratio'].mean(),
            'major_slouch_ratio': group['major_slouch_ratio'].mean(),
            'num_clips': len(group)
        }
        session_rows.append(row)

    return pd.DataFrame(session_rows)

def process_sessions():
    # This function processes the clip summary csv to create session summaries
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df_sessions = process_sessions_from_csv()
    df_sessions.to_csv(OUTPUT_CSV, index=False)
    print(f"Session summary saved to {OUTPUT_CSV}")
    print(df_sessions.head())

if __name__ == "__main__":
    process_sessions()
