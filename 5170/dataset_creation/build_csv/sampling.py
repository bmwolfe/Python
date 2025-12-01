import pandas as pd

INPUT_CSV = "dataset_creation/summaries/clip_summary_all.csv"
OUTPUT_CSV = "dataset_creation/summaries/manual_review_sample_all.csv"
SAMPLE_SIZE = 8

def create_manual_review_csv():
    # This function creates a stratified sample of clips for manual review
    df = pd.read_csv(INPUT_CSV)
    
    required_cols = {"dominant_label", "upright_ratio", "minor_slouch_ratio", "major_slouch_ratio"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Missing one or more required columns: {required_cols}")

    # Here we create a slouch score based on the posture ratios
    df["slouch_score"] = (
        0 * df["upright_ratio"] +
        1 * df["minor_slouch_ratio"] +
        2 * df["major_slouch_ratio"]
    )

    # Normalize to 0-1 just in case of rounding issues
    df["slouch_score"] = df["slouch_score"].clip(0, 1)

    # this creates buckets for slouch score
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
    df["slouch_bucket"] = pd.cut(df["slouch_score"], bins=bins, labels=labels, include_lowest=True)

    # here we create a combined strata column
    df["strata"] = df["dominant_label"].astype(str) + "_" + df["slouch_bucket"].astype(str)

    # this draws samples from each strata evenly
    unique_strata = df["strata"].value_counts().index
    n_strata = len(unique_strata)
    samples_per_strata = max(1, SAMPLE_SIZE // n_strata)

    samples = (
    df.groupby("strata", group_keys=False)
        .apply(lambda x: x.sample(min(len(x), samples_per_strata), random_state=42))
    )

    samples = samples.reset_index(drop=True)

    # If sample size is under target, top up random remainder
    if len(samples) < SAMPLE_SIZE:
        remainder = SAMPLE_SIZE - len(samples)
        leftover = df[~df.index.isin(samples.index)].sample(remainder, random_state=42)
        samples = pd.concat([samples, leftover], ignore_index=True)

    # shuffle and save to a manual review csv
    samples = samples.sample(frac=1, random_state=42).reset_index(drop=True)
    samples.to_csv(OUTPUT_CSV, index=False)

    print(f"Stratified sample created: {OUTPUT_CSV}")
    print(f"{len(samples)} clips selected across {n_strata} strata.")
    print(samples[["clip_name", "dominant_label", "slouch_score", "slouch_bucket"]].head(10))

if __name__ == "__main__":
    create_manual_review_csv()