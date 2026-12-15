
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import PowerTransformer, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "Stage 3" / "Stage3Data"
OUTPUT_DIR = PROJECT_ROOT / "Stage5" / "Stage5Data"


def normalize_data(root: Path = INPUT_DIR):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(root.glob("Participant_*.csv"))

    if not files:
        raise FileNotFoundError(f"No CSV files found in {root}")

    for file in files:

        df = pd.read_csv(file)

        # Select numerical columns only
        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        # Exclude constant columns
        numeric_columns = [
            col for col in numeric_columns
            if df[col].nunique() > 1
        ]

        if numeric_columns:

            # Handle missing values
            medians = df[numeric_columns].median()
            df[numeric_columns] = df[numeric_columns].fillna(medians)

            # Correct skewness using Yeo-Johnson
            power_transformer = PowerTransformer(
                method="yeo-johnson",
                standardize=False
            )

            transformed = power_transformer.fit_transform(
                df[numeric_columns]
            )

            # Scale features
            scaler = StandardScaler()

            df[numeric_columns] = scaler.fit_transform(
                transformed
            )

        # Save normalized participant data
        output_file = OUTPUT_DIR / file.name
        df.to_csv(output_file, index=False)

        print(f"Normalized: {file.name}")

    print("\nNormalization complete!")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    normalize_data()
