
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "Stage5" / "NewStage5Data"
PLOT_DIR = PROJECT_ROOT / "Stage5" / "Plots"


def load_all_labeled(root: Path = PROCESSED_DIR) -> pd.DataFrame:

    # Find all files matching the pattern (e.g., Participant_1_GZ.csv)
    files = sorted(root.glob("Participant_*.csv"))

    if not files:
        raise FileNotFoundError(f"No labeled files in {root}")

    dfs = []

    for f in files:
        df = pd.read_csv(f)

        # Extract participant ID from filename if column doesn't exist
        if "Participant" not in df.columns:
            df["Participant"] = f.stem.split("_")[1]

        dfs.append(df)

    # Combine all participant DataFrames
    combined_df = pd.concat(dfs, ignore_index=True)

    return combined_df


def inspect_data(df: pd.DataFrame) -> None:
    """Print a quick overview of the dataset."""

    print("\n--- DATAFRAME INFO ---")
    df.info()

    print("\n--- DESCRIPTIVE STATISTICS ---")
    print(df.describe())

    print("\n--- MISSING VALUES ---")
    print(
        df.isna()
        .mean()
        .sort_values(ascending=False)
        .head(30)
    )


def plot_feature_histograms(df: pd.DataFrame) -> None:
    """Plot histograms for all numeric features."""

    # Select numeric columns only
    numeric_df = df.select_dtypes(include="number")
# drop numeric columns in the list below.
    numeric_df = numeric_df.drop(
        columns=[
            "Participant",
            "participant_id",
            "window_id",
            "start_time",
            "end_time"
        ],
        errors="ignore"
    )

    if numeric_df.empty:
        print("No numeric features available for plotting.")
        return

    # Plot histograms
    numeric_df.hist(
        bins=30,
        figsize=(25, 25),
        edgecolor="black",
        grid=False
    )

    plt.suptitle("Feature Distributions", fontsize=18)
    plt.tight_layout(rect=(0, 0, 1, 0.97))

    # Create the output folder
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Save the figure
    plt.savefig(
        PLOT_DIR / "Feature_Distributions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        PLOT_DIR / "Feature_Distributions.pdf",
        bbox_inches="tight"
    )

    plt.show()


if __name__ == "__main__":

    # Load combined dataset
    df = load_all_labeled()

    # Inspect dataset
    inspect_data(df)

    # Visualize feature distributions
    plot_feature_histograms(df)
