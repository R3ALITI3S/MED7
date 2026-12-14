"""
This is stage 2 of the project - which is Preprocessing
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

# Select the folder containing your CSV files
folder_path = r"..\ProcessedData"

# Find all CSV files in the folder
csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

# Check that CSV files were found - i struggled
if not csv_files:
    raise FileNotFoundError("No CSV files found in the selected folder :(")

# output folder
output_folder = r"..\Stage2-data"
plot_output_folder = r"..\Plots"

# do the folders exitst?
os.makedirs(output_folder, exist_ok=True)
os.makedirs(plot_output_folder, exist_ok=True)

# Import and combine all CSV files into a dataframe
dataframes = []

# concat = concatenate - join all data into one.
# I really don't know if this is needed or we still should keep them separate. - Probably separate
# df = pd.concat(dataframes, ignore_index=True)

# Process each CSV file individually no concats
print("Files imported:", len(csv_files))

# Blink duration limits, in seconds
MIN_BLINK_DURATION = 0.030 # 0.03 s
MAX_BLINK_DURATION = 3.000 # 3s

for file in csv_files:
    print(f"\nProcessing: {os.path.basename(file)}")

    # Import current CSV
    df = pd.read_csv(file)

    # Keep track of original filename - we dont really need this to be in the plots
    # df["source_file"] = os.path.basename(file)

    print("\nAvailable CSV columns:")
    print(df.columns.tolist())
    print(df.head())

    # Check that the columns needed for preprocessing are present
    required_columns = [
        "timestamp",
        "eyeleft.pupildiameter",
        "eyeright.pupildiameter",
        "gaze2d_x",
        "gaze2d_y",
        "gaze3d_x",
        "gaze3d_y",
        "gaze3d_z",
    ]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise KeyError(
            f"{os.path.basename(file)} is missing required columns: {missing_columns}"
        )

    # Make sure timestamp and pupil measurements are numeric
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["eyeleft.pupildiameter"] = pd.to_numeric(
        df["eyeleft.pupildiameter"], errors="coerce"
    )
    df["eyeright.pupildiameter"] = pd.to_numeric(
        df["eyeright.pupildiameter"], errors="coerce"
    )

    # Remove rows without a usable timestamp; the remaining rows are sorted by time
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Check for duplicate timestamps because time differences are used below
    if df["timestamp"].duplicated().any():
        print("Warning: duplicate timestamps found. Keeping the first occurrence.")
        df = df.drop_duplicates(subset="timestamp", keep="first").reset_index(drop=True)

    print("\nPUPIL DATA CHECK")
    print("----------------")

    left = df["eyeleft.pupildiameter"]
    right = df["eyeright.pupildiameter"]

    print("Left pupil NaN:", left.isna().sum())
    print("Right pupil NaN:", right.isna().sum())
    print("Left pupil zero:", (left == 0).sum())
    print("Right pupil zero:", (right == 0).sum())
    print("Both eyes NaN:", (left.isna() & right.isna()).sum())
    print("Both eyes zero:", ((left == 0) & (right == 0)).sum())

    # Drop invalid samples; interpolate short gaps (e.g., linear interpolation up to 75–100 ms); mark longer gaps as missing.
    # I got these samples from an ealier step - STAGE-2!
    # Validity mask for gaze processing only.
    # IMPORTANT: Do not use this mask to delete rows before blink detection.
    valid = (
        df["gaze2d_x"].notna()
        & df["gaze2d_y"].notna()
        & df["gaze3d_x"].notna()
        & df["gaze3d_y"].notna()
        & df["gaze3d_z"].notna()
    )
    df["gaze_valid"] = valid

    print(
        "Both pupils missing:",
        (
            df["eyeleft.pupildiameter"].isna()
            & df["eyeright.pupildiameter"].isna()
        ).sum()
    )
    print("Invalid gaze samples:", (~valid).sum())
    print("Total samples retained:", len(df))

    # Pupil preprocessing: remove blink artifacts, interpolate, then baseline-correct per trial (subtract trial mean or divide by trial mean) — raw pupil size varies with luminance.
    # Detect blinks using eye validity and pupil measurements.
    # In this implementation, a blink candidate is a period where BOTH pupil measurements are missing.

    # Identify periods where BOTH eyes have no pupil data
    df["blink_candidate"] = (
        df["eyeleft.pupildiameter"].isna()
        & df["eyeright.pupildiameter"].isna()
    )

    print("\nBLINK DATA CHECK")
    print("----------------")
    print("Both eyes missing:", int(df["blink_candidate"].sum()))

    # Calculate sampling interval using the timestamp column (timestamps are in seconds)
    timestamps = df["timestamp"].to_numpy(dtype=float)
    sampling_intervals = np.diff(timestamps)
    positive_intervals = sampling_intervals[sampling_intervals > 0]

    if len(positive_intervals) == 0:
        raise ValueError(
            f"Could not calculate a positive sampling interval for {os.path.basename(file)}."
        )

    sampling_interval = float(np.median(positive_intervals))
    print("Sampling interval (seconds):", sampling_interval)

    # Identify continuous missing-data periods
    candidates = df["blink_candidate"].to_numpy(dtype=bool)
    time_gaps = np.diff(timestamps)
    breaks = np.zeros(len(df), dtype=bool)

    if len(df) > 1:
        # A new period starts after a non-candidate sample or a large timestamp gap
        breaks[1:] = (
            (~candidates[:-1])
            | (time_gaps > 1.5 * sampling_interval)
        )

    groups = np.cumsum(breaks)

    # Initialize blink columns in the existing dataset
    blink_events = []

    df["blink"] = False
    df["blink_number"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["blink_duration_s"] = np.nan
    df["start_time_s"] = np.nan
    df["end_time_s"] = np.nan

    for group in np.unique(groups[candidates]):
        positions = np.where((groups == group) & candidates)[0]

        if len(positions) == 0:
            continue

        start_time = timestamps[positions[0]]
        # Include one sampling interval after the final missing sample
        end_time = timestamps[positions[-1]] + sampling_interval
        duration = end_time - start_time

        # All events shorter than 30 ms or longer than 3 seconds are excluded
        if MIN_BLINK_DURATION <= duration <= MAX_BLINK_DURATION:
            blink_number = len(blink_events) + 1

            blink_events.append({
                "blink_number": blink_number,
                "start_time_s": start_time,
                "end_time_s": end_time,
                "duration_s": duration
            })

            # Add blink information directly to the existing dataset
            df.loc[positions, "blink"] = True
            df.loc[positions, "blink_number"] = blink_number
            df.loc[positions, "blink_duration_s"] = duration

    print("\nBLINK DETECTION RESULTS")
    print("-----------------------")
    print("Total candidate samples:", int(candidates.sum()))
    print("Continuous missing-data periods:", len(np.unique(groups[candidates])))
    print("Accepted blinks:", len(blink_events))

    print(
        "Rejected candidate periods:",
        len(np.unique(groups[candidates])) - len(blink_events)
    )

    if len(blink_events) > 0:
        blink_durations = [blink["duration_s"] for blink in blink_events]

        print(
            "Mean blink duration:",
            f"{np.mean(blink_durations):.3f} seconds"
        )

    # The interpolation step, with gaze and pupil
    # Interpolate short gaps in gaze coordinates only.
    # Pupil data are deliberately not interpolated until after blink detection.
    for column in ["gaze2d_x", "gaze2d_y"]:
        # find the missing values in the current column
        missing = df[column].isna()

        # calculate using the timestamp column, it estimates the values between the valid samples
        interpolated = df[column].interpolate(
            method="linear",
            limit_area="inside"
        )

        # check the missing timestamp individual to determine the gap duration
        for position in np.where(missing.to_numpy())[0]:
            # find the closest before and after valid timestamps
            before_positions = np.where(
                df[column].notna().to_numpy()[:position]
            )[0]
            after_positions = np.where(
                df[column].notna().to_numpy()[position + 1:]
            )[0]

            if len(before_positions) and len(after_positions):
                before_position = before_positions[-1]
                after_position = position + 1 + after_positions[0]
                gap = (
                    timestamps[after_position] - timestamps[before_position]
                )

                # and if the gap is 100 milliseconds or less
                if gap <= 0.100:
                    df.loc[position, column] = interpolated.iloc[position]

    # Light smoothing (median filter, window ~5 samples) to reduce noise, then compute velocity per sample: v = dist(gaze_t, gaze_t-1) / dt in °/s (convert px→deg using viewing distance or tracker calibration).
    # The rolling median filter, 5 samples to calculate the median of each sample, center=True centres the window around each sample
    # min_periods=1 allows smoothing even when fewer than 5 samples are available
    df["gaze2d_x_smooth"] = df["gaze2d_x"].rolling(
        window=5, center=True, min_periods=1
    ).median()

    df["gaze2d_y_smooth"] = df["gaze2d_y"].rolling(
        window=5, center=True, min_periods=1
    ).median()

    # Define the physical screen dimensions in metres
    screen_width = 0.531
    screen_height = 0.299

    # Define the distance between the participant and the screen
    viewing_distance = 3

    # Convert normalized horizontal gaze coordinates (0–1) into metres
    # Subtract 0.5 to center the coordinates around the middle of the screen
    x_m = (df["gaze2d_x_smooth"] - 0.5) * screen_width
    y_m = (0.5 - df["gaze2d_y_smooth"]) * screen_height

    # Convert horizontal gaze positions from meters into degrees
    df["angle_x"] = np.degrees(
        np.arctan2(x_m, viewing_distance)
    )

    # the same for vertical
    df["angle_y"] = np.degrees(
        np.arctan2(y_m, viewing_distance)
    )

    # calculates the time difference between the consecutive gaze samples (seconds)
    dt = df["timestamp"].diff()

    # Calculates the change in horizontal and vertical degrees
    dx = df["angle_x"].diff()
    dy = df["angle_y"].diff()

    # clculate the angular distance travelled between the consecutive samples
    distance = np.sqrt(dx**2 + dy**2)

    # Calculate gaze velocity in degrees per second (°/s)
    df["velocity"] = distance / dt

    # Set velocity to missing when the time difference between the samples are zero or negative.
    df.loc[dt <= 0, "velocity"] = np.nan

    # Event detection: I-VT (velocity-threshold, e.g., 30°/s) or I-DT (dispersion-threshold) to segment fixations, saccades, smooth pursuit; detect blinks (validity gaps). Libraries: pymovements or pygaze do this off the shelf.
    # Classify the fixations, saccades and invalid samples.

    IVT_THRESHOLD = 30.0 # The threshold is set to 30 degrees per second (°/s)

    # Classify each gaze sample according to its angular velocity
    df["event"] = np.where(
        # if velocity is missing or invalid, the sample is unclassifed
        df["velocity"].isna(),
        "unclassified",

        # If velocity is at or below 30 °/s, classify it as a fixation
        # If velocity is above 30 °/s, classify it as a saccade
        np.where(
            df["velocity"] <= IVT_THRESHOLD,
            "fixation",
            "saccade"
        )
    )

    # Mark accepted blink samples as blinks after the I-VT classification
    df.loc[df["blink"], "event"] = "blink"

    # PUPILS
    df["pupil_mean"] = df[
        ["eyeleft.pupildiameter", "eyeright.pupildiameter"]
    ].mean(axis=1)

    # Remove blink artifacts from the pupil signal
    df.loc[df["blink"], "pupil_mean"] = np.nan

    # Interpolate internal missing pupil values after blink detection.
    # This does not change the original left/right pupil columns or blink detection results.
    df["pupil_interpolated"] = df["pupil_mean"].interpolate(
        method="linear",
        limit_area="inside"
    )

    # Baseline correction: subtract the mean pupil diameter for this recording
    pupil_baseline = df["pupil_interpolated"].mean()
    df["pupil_corrected"] = df["pupil_interpolated"] - pupil_baseline

    # Relative pupil diameter (ratio to the recording mean)
    if pd.notna(pupil_baseline) and pupil_baseline != 0:
        df["pupil_relative"] = df["pupil_interpolated"] / pupil_baseline
    else:
        df["pupil_relative"] = np.nan

    # Drift correction: if calibration was checked per trial, apply the measured offset.
    # Define the measured horizontal and vertical drift offsets, if we had any? - we callibrated the glasses firstly during the tests?
    DRIFT_X = 0.02
    DRIFT_Y = -0.01

    # corrected gaze by subtracting the horizontal drift
    df["gaze_x_corrected"] = (
        df["gaze2d_x_smooth"] - DRIFT_X
    )

    # corrected gaze by subtracting the vertical drift
    df["gaze_y_corrected"] = (
        df["gaze2d_y_smooth"] - DRIFT_Y
    )

    # Display preprocessed data
    print("\nPreprocessed eye-tracking data:")
    # round them to numerical values
    print(df.round(4).to_string(index=False))

    # Plot results
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    # Gaze position
    axes[0].plot(
        df["timestamp"],
        df["gaze2d_x"],
        label="Raw gaze X"
    )

    axes[0].plot(
        df["timestamp"],
        df["gaze2d_x_smooth"],
        label="Smoothed gaze X"
    )

    axes[0].plot(
        df["timestamp"],
        df["gaze_x_corrected"],
        label="Corrected gaze X"
    )

    axes[0].set_ylabel("Gaze X")
    axes[0].legend()
    axes[0].grid()

    # Angular velocity
    axes[1].plot(
        df["timestamp"],
        df["velocity"],
        label="Velocity"
    )

    axes[1].axhline(
        IVT_THRESHOLD,
        linestyle="--",
        label="I-VT threshold"
    )

    axes[1].set_ylabel("Velocity (°/s)")
    axes[1].legend()
    axes[1].grid()

    # Pupil diameter
    axes[2].plot(
        df["timestamp"],
        df["pupil_mean"],
        label="Raw pupil"
    )

    axes[2].plot(
        df["timestamp"],
        df["pupil_corrected"],
        label="Corrected pupil"
    )

    axes[2].set_ylabel("Pupil diameter")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].legend()
    axes[2].grid()

    plt.title(os.path.basename(file))
    plt.tight_layout()
    plt.show()
    plt.close(fig)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        sharex=True
    )

    # Plot left and right pupil measurements
    axes[0].plot(
        df["timestamp"],
        df["eyeleft.pupildiameter"],
        label="Left pupil"
    )

    axes[0].plot(
        df["timestamp"],
        df["eyeright.pupildiameter"],
        label="Right pupil"
    )

    # Highlight detected blinks
    for blink in blink_events:
        axes[0].axvspan(
            blink["start_time_s"],
            blink["end_time_s"],
            color="green",
            alpha=0.25
        )

        axes[1].axvspan(
            blink["start_time_s"],
            blink["end_time_s"],
            alpha=0.25,
        )

    axes[0].set_ylabel("Pupil diameter")
    axes[0].set_title("Pupil measurements and detected blinks")
    axes[0].legend()
    axes[0].grid()

    # Plot blink candidate signal
    axes[1].plot(
        df["timestamp"],
        df["blink_candidate"].astype(int),
        color="red",
        label="Blink candidates"
    )

    axes[1].plot(
        df["timestamp"],
        df["blink"].astype(int),
        color="green",
        label="Accepted blinks"
    )

    axes[1].set_ylabel("Blink detection")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_yticks([0, 1])
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()

    # Save blink plot
    filename = os.path.splitext(os.path.basename(file))[0]

    blink_plot_path = os.path.join(
        plot_output_folder,
        f"{filename}_blink_detection.png"
    )

    plt.savefig(
        blink_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)
    blink_plot_path = os.path.join(
        plot_output_folder,
        f"{filename}_blink_detection.png"
    )
    print(f"Blink plot saved: {blink_plot_path}")

    # Save preprocessed data
    output_path = os.path.join(
        output_folder,
        f"{filename}_preprocessed.csv"
    )

    df.to_csv(output_path, index=False)

    print(f"Preprocessed data saved: {output_path}")
    print(f"Remaining samples: {len(df):,}")

print("\nAll preprocessing completed!")
print(f"Successfully processed {len(csv_files)} CSV files.")

print("First timestamp:", df["timestamp"].min())
print("Last timestamp:", df["timestamp"].max())
print("Recording duration:", df["timestamp"].max() - df["timestamp"].min())

# wow 500 lines, this could be split up into seperate files
