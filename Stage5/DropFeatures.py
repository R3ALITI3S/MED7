
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "Stage 3" / "Stage3Data"
OUTPUT_DIR = PROJECT_ROOT / "Stage5" / "FeatureDrop"


# Write the feature names you want to remove
FEATURES_TO_REMOVE = [
    "validity_left",
    "validity_right",
    "start_time_s",
    "end_time_s",
]


def remove_features(root: Path = INPUT_DIR):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(root.glob("Participant_*.csv"))

    if not files:
        raise FileNotFoundError(f"No CSV files found in {root}")

    for file in files:

        df = pd.read_csv(file)

        # Identify features that actually exist in the dataset
        existing_features = [
            feature for feature in FEATURES_TO_REMOVE
            if feature in df.columns
        ]

        # Remove selected features
        df.drop(columns=existing_features, inplace=True)

        # Save reduced dataset
        output_file = OUTPUT_DIR / file.name
        df.to_csv(output_file, index=False)

        print(
            f"Processed: {file.name} | "
            f"Removed: {existing_features}"
        )

    print("\nFeature removal complete!")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    remove_features()
