import pandas as pd

def assign_health_clip(row):
    # This function assigns health level based on audio volume and posture metrics
    assessment = {}
    score = 0

    if row['volume_label'] == 'loud':
        assessment['audio'] = 'too loud'
    elif row['volume_label'] == 'quiet':
        assessment['audio'] = 'quiet and balanced'
        score += 1.5
    else:  
        assessment['audio'] = 'moderate volume'
        score += 1

    upright = row['upright_ratio']
    minor = row['minor_slouch_ratio']
    major = row['major_slouch_ratio']

    if major >= 0.7 or minor > 0.75:
        assessment['posture'] = 'slouching needs improvement'
    elif minor <= 0.75 and upright < 0.7:
        assessment['posture'] = 'minor slouching present but acceptable'
        score += 0.75
    elif upright >= 0.7:
        assessment['posture'] = 'good posture'
        score += 2
    else:
        assessment['posture'] = 'average posture'
        score += 1.25

    overall_health = 'healthy' if score >= 2.50 else 'unhealthy'

    return overall_health, assessment

def determine_clip_health():
    # This function reads the clip summary csv, applies health assessment, and saves the results
    df_clips = pd.read_csv("dataset_creation/summaries/clip_summary_all.csv")

    def apply_health(row):
        # assign health level and assessments for each clip
        health, assessment = assign_health_clip(row)
        return pd.Series({
            'health_level': health,
            'audio_assessment': assessment['audio'],
            'posture_assessment': assessment['posture']
        })

    df_clips[['health_level', 'audio_assessment', 'posture_assessment']] = df_clips.apply(apply_health, axis=1)

    # save back to csv
    df_clips.to_csv("dataset_creation/summaries/clip_summary_all_health.csv", index=False)
    print("Health assessment added to clips CSV")


if __name__ == "__main__":
    determine_clip_health()