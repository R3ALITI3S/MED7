import numpy as np
import pandas as pd
from pathlib import Path

# Define project directories relative to this script's location
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "Stage 3" / "Stage3Data"


def load_all_labeled(root: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load and combine all participant CSV files from the processed data directory."""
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

    # Combine all participant DataFrames into a single table
    combined_df = pd.concat(dfs, ignore_index=True)

    return combined_df


if __name__ == "__main__":

    # Load combined dataset across all participants
    df = load_all_labeled()

    # Reference column names and thresholds
    VELOCITY_COL = "velocity"
    X_COL = "angle_x"
    Y_COL = "angle_y"
    MICROSACCADE_MAX_AMP = 0.025  # Amplitude cutoff in same units as X_COL/Y_COL (e.g., degrees)

    # Assign a unique ID to each contiguous block of identical events per participant
    df["event_id"] = (
        df.groupby("Participant")["event"]
        .transform(lambda s: (s != s.shift()).cumsum())
    )

    # ======================== SACCADES ========================
    # Filter for saccade samples and group them into distinct saccade events
    saccades = df[df["event"] == "saccade"]
    saccade_grouped = saccades.groupby(["Participant", "event_id"])
    saccade_events = saccade_grouped.ngroups
    saccade_count = len(saccades)

    # Velocity metrics: average speed across individual saccades vs. single highest sample spike
    per_saccade_mean_vel = saccade_grouped[VELOCITY_COL].mean()
    mean_saccade_vel = per_saccade_mean_vel.mean()
    max_saccade = saccades[VELOCITY_COL].max()

    # Amplitude metrics: straight-line Euclidean distance from start to end of each saccade
    grouped = saccades.groupby(["Participant", "event_id"])
    dx = grouped[X_COL].last() - grouped[X_COL].first()
    dy = grouped[Y_COL].last() - grouped[Y_COL].first()
    saccade_amplitudes = np.hypot(dx, dy)

    mean_saccade_amp = saccade_amplitudes.mean()
    max_saccade_amp = saccade_amplitudes.max()

    # ======================== MICROSACCADES ========================
    # Identify saccade events whose amplitude falls below the microsaccade threshold
    micro_mask = saccade_amplitudes < MICROSACCADE_MAX_AMP
    micro_keys = saccade_amplitudes[micro_mask].index

    # Filter raw saccade rows to keep only samples belonging to qualifying microsaccades
    micro_saccades = saccades.set_index(["Participant", "event_id"]).loc[
        saccades.set_index(["Participant", "event_id"]).index.isin(micro_keys)
    ]

    # Calculate microsaccade velocity metrics (safely return NaN if none exist)
    micro_count = len(micro_keys)
    mean_micro_vel = per_saccade_mean_vel[micro_mask].mean() if micro_count > 0 else np.nan
    max_micro_vel = micro_saccades[VELOCITY_COL].max() if micro_count > 0 else np.nan

    # Calculate microsaccade amplitude metrics
    micro_amps = saccade_amplitudes[micro_mask]
    mean_micro_amp = micro_amps.mean() if micro_count > 0 else np.nan
    max_micro_amp = micro_amps.max() if micro_count > 0 else np.nan

    # ======================== FIXATIONS ========================
    # Filter for fixation samples and group them into distinct fixation events
    fixations = df[df["event"] == "fixation"]
    fixation_count = fixations.groupby(["Participant", "event_id"]).ngroups
    fixation_ids = len(fixations)

    # Calculate spatial spread (standard deviation) along X and Y within each fixation
    fix_grouped = fixations.groupby(["Participant", "event_id"])
    std_x = fix_grouped[X_COL].std()
    std_y = fix_grouped[Y_COL].std()

    # Combined 2D dispersion per fixation (returns NaN for single-sample fixations)
    fixation_dispersion = np.hypot(std_x, std_y)

    mean_fix_disp = fixation_dispersion.mean()
    max_fix_disp = fixation_dispersion.max()

    # ======================== SUMMARY OUTPUT ========================
    print("------- Saccade -------")
    print(f"Saccade count: {saccade_count}")
    print(f"Saccade events: {saccade_events}")
    print(f"Mean Saccade Velocity: {mean_saccade_vel}")
    print(f"Max Saccade Velocity: {max_saccade}")
    # print(f"Saccade Amplitude: {saccade_amplitudes}")
    print(f"Mean Saccade Amplitude: {mean_saccade_amp}")
    print(f"Max Saccade Amplitude: {max_saccade_amp}")

    print("------- Microsaccade -------")
    print(f"Microsaccade count (< {MICROSACCADE_MAX_AMP}s): {micro_count}")
    print(f"Mean Microsaccade Velocity: {mean_micro_vel}")
    print(f"Max Microsaccade Velocity: {max_micro_vel}")
    print(f"Mean Microsaccade Amplitude: {mean_micro_amp}")
    print(f"Max Microsaccade Amplitude: {max_micro_amp}")

    print("------- Fixation -------")
    print(f"Fixation count: {fixation_ids}")
    print(f"Fixation events: {fixation_count}")
    # print(f"Fixation standard deviation x: {std_x}")
    # print(f"Fixation standard deviation y: {std_y}")
    print(f"Mean Fixation Dispersion: {mean_fix_disp}")
    print(f"Max Fixation Dispersion: {max_fix_disp}")