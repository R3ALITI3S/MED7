
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "Stage5" / "NewStage5Data"
PLOT_DIR = PROJECT_ROOT / "Stage5" / "Plots"


def load_data():

    files = sorted(DATA_DIR.glob("Participant_*_Features.csv"))

    if not files:
        raise FileNotFoundError(f"No files found in {DATA_DIR}")

    df = pd.concat(
        [pd.read_csv(file) for file in files],
        ignore_index=True
    )

    # Exclude Participant 13 due to missing Stage 2 data
    df = df[df["participant_id"] != 13]

    return df


def analyze_missing_values(df):

    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": df.isna().mean() * 100
    })

    missing = missing[
        missing["missing_count"] > 0
    ]

    missing = missing.sort_values(
        "missing_percentage",
        ascending=False
    )

    print("\n--- MISSING VALUES ---")
    print(missing.round(2).to_string())

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    missing.to_csv(
        PLOT_DIR / "Missing_Values.csv"
    )

    # Plot features with missing values
    fig, ax = plt.subplots(figsize=(12, 14))

    missing["missing_percentage"].sort_values().plot(
        kind="barh",
        ax=ax
    )

    ax.set_xlabel("Missing values (%)")
    ax.set_ylabel("Feature")
    ax.set_title("Missing Values per Feature")
    ax.set_xlim(0, 100)

    ax.bar_label(
        ax.containers[0],
        fmt="%.1f%%",
        padding=3
    )

    plt.tight_layout()

    fig.savefig(
        PLOT_DIR / "Missing_Values.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        PLOT_DIR / "Missing_Values.pdf",
        bbox_inches="tight"
    )

    plt.show()

def analyze_saccade_amplitude(df):

    missing = df["mean_saccade_amplitude"].isna()

    no_saccades = (
        missing & (df["saccade_count"] == 0)
    )

    has_saccades = (
        missing & (df["saccade_count"] > 0)
    )

    missing_count = (
        missing & df["saccade_count"].isna()
    )

    print("\n--- SACCADE AMPLITUDE ANALYSIS ---")

    print(f"Missing amplitude: {missing.sum()}")

    print(f"No saccades detected: {no_saccades.sum()}")

    print(f"Saccades detected but no amplitude: {has_saccades.sum()}")

    print(f"Missing saccade count: {missing_count.sum()}")

if __name__ == "__main__":

    df = load_data()
    print("\n--- MISSING DWELL RATIOS PER PARTICIPANT ---")

    print(
        df.groupby("participant_id")[
            ["robot_dwell_ratio", "tv_dwell_ratio"]
        ].apply(lambda x: x.isna().sum())
    )


    def analyze_remaining_features(df):

        checks = [
            ("robot_mean_fixation_duration", "robot_fixation_count"),
            ("tv_mean_fixation_duration", "tv_fixation_count"),
            ("robot_mean_confidence", "robot_ratio"),
            ("tv_mean_confidence", "tv_ratio"),
            ("mean_saccade_velocity", "saccade_count"),
            ("max_saccade_velocity", "saccade_count")
        ]

        print("\n--- REMAINING MISSING VALUE ANALYSIS ---")

        for feature, reference in checks:
            missing = df[feature].isna()

            no_activity = (
                    missing & (df[reference] == 0)
            ).sum()

            has_activity = (
                    missing & (df[reference] > 0)
            ).sum()

            missing_reference = (
                    missing & df[reference].isna()
            ).sum()

            print(f"\n--- {feature} ---")
            print(f"Total missing: {missing.sum()}")
            print(f"No corresponding activity: {no_activity}")
            print(f"Activity present but value missing: {has_activity}")
            print(f"Missing reference data: {missing_reference}")

    print(f"Total windows: {len(df)}")

    analyze_missing_values(df)

if __name__ == "__main__":

    df = load_data()

    print(f"Total windows: {len(df)}")

    analyze_remaining_features(df)