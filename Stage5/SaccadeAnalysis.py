
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "Stage 3" / "Stage3Data"
PLOT_DIR = PROJECT_ROOT / "Stage5" / "Plots"

MAX_GAP = 0.1
EXCLUDED_PARTICIPANTS = [7, 8, 13]


def load_data():

    files = sorted(DATA_DIR.glob("Participant_*_GZ_AOI.csv"))

    if not files:
        raise FileNotFoundError(f"No files found in {DATA_DIR}")

    dfs = []

    for file in files:

        participant_id = int(file.stem.split("_")[1])

        if participant_id in EXCLUDED_PARTICIPANTS:
            continue

        df = pd.read_csv(file)
        df["participant_id"] = participant_id

        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def analyze_saccades(df):

    results = []

    for participant_id, participant in df.groupby("participant_id"):

        participant = participant.sort_values("timestamp").copy()

        participant = participant[
            np.isfinite(participant["timestamp"])
        ].copy()

        dt = participant["timestamp"].diff()

        participant["event_id"] = (
            participant["event"].ne(participant["event"].shift())
            | (dt > MAX_GAP)
            | (dt <= 0)
        ).cumsum()

        usable = participant[
            participant["gaze_valid"] & ~participant["blink"]
        ]

        saccades = usable[
            usable["event"] == "saccade"
        ]

        grouped = saccades.groupby("event_id")

        for event_id, event in grouped:

            sample_count = len(event)

            valid_angles = event[
                ["angle_x", "angle_y"]
            ].dropna()

            results.append({
                "participant_id": participant_id,
                "event_id": event_id,
                "sample_count": sample_count,
                "valid_angle_samples": len(valid_angles),
                "missing_angle_samples": (
                    sample_count - len(valid_angles)
                ),
                "duration_ms": (
                    event["timestamp"].iloc[-1]
                    - event["timestamp"].iloc[0]
                ) * 1000
            })

    return pd.DataFrame(results)


def summarize_results(events):

    total = len(events)

    if total == 0:
        print("No saccade events found.")
        return

    single_sample = (events["sample_count"] == 1).sum()

    multiple_samples = (events["sample_count"] >= 2).sum()

    missing_angles = (
        events["missing_angle_samples"] > 0
    ).sum()

    insufficient_angles = (
        events["valid_angle_samples"] < 2
    ).sum()

    print("\n--- SACCADE EVENT ANALYSIS ---")
    print(f"Total saccade events: {total}")
    print(f"Single-sample saccades: {single_sample}")
    print(f"Multiple-sample saccades: {multiple_samples}")

    print(
        f"Single-sample percentage: "
        f"{single_sample / total * 100:.2f}%"
    )

    print(f"Events with missing angles: {missing_angles}")

    print(
        f"Events with fewer than two valid angle samples: "
        f"{insufficient_angles}"
    )

    print("\n--- SAMPLES PER SACCADE ---")

    print(
        events["sample_count"]
        .value_counts()
        .sort_index()
    )

    print("\n--- PER PARTICIPANT ---")

    summary = events.groupby("participant_id").agg(
        total_saccades=("event_id", "count"),
        mean_samples=("sample_count", "mean"),
        single_sample_saccades=(
            "sample_count",
            lambda x: (x == 1).sum()
        )
    )

    summary["single_sample_percentage"] = (
        summary["single_sample_saccades"]
        / summary["total_saccades"] * 100
    )

    print(summary.round(2).to_string())

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    events.to_csv(
        PLOT_DIR / "Saccade_Events.csv",
        index=False
    )

    summary.to_csv(
        PLOT_DIR / "Saccade_Summary.csv"
    )


if __name__ == "__main__":

    df = load_data()

    print(f"Total gaze samples: {len(df)}")

    events = analyze_saccades(df)

    summarize_results(events)
