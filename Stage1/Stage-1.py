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

# do the folders exitst?
os.makedirs(output_folder, exist_ok=True)

# Import and combine all CSV files into a dataframe
dataframes = []


# concat = concatenate - join all data into one.
# I really don't know if this is needed or we still should keep them separate. - Probably separate
# df = pd.concat(dataframes, ignore_index=True)

# Process each CSV file individually no concats
print("Files imported:", len(csv_files))

for file in csv_files:
    print(f"\nProcessing: {os.path.basename(file)}")

    # Import current CSV
    df = pd.read_csv(file)

    # Keep track of original filename
    df["source_file"] = os.path.basename(file)

    print("\nAvailable CSV columns:")

    print(df.columns.tolist())
    print(df.head())

    # Drop invalid samples; interpolate short gaps (e.g., linear interpolation up to 75–100 ms); mark longer gaps as missing.
    # I got these samples from an ealier step - STAGE-2!
    valid = (
        (df["gaze_valid"] == 1)
        & (df["validity_left"] == 1)
        & (df["validity_right"] == 1)
        & df["gaze2d_x"].notna()
        & df["gaze2d_y"].notna()
        & df["gaze3d_x"].notna()
        & df["gaze3d_y"].notna()
        & df["gaze3d_z"].notna()
        & df["eyeleft.pupildiameter"].notna()
        & df["eyeright.pupildiameter"].notna()
    )
    invalid_count = (~valid).sum() # needed this in line 58.
    df = df[valid].copy() # all the valid scores.

    print(f"Invalid gaze samples removed: {invalid_count:,}")
    print(f"Remaining samples: {len(df):,}\n")

    df = df.set_index("timestamp")

    # The interpolation step, with gaze and pupil
    for column in ["gaze2d_x", "gaze2d_y", "eyeleft.pupildiameter", "eyeright.pupildiameter"]:

        # find the missing values in the current column
        missing = df[column].isna()
        # calculate using the timestamp index, it estimates the values between the valid samples
        interpolated = df[column].interpolate(
            method="index", limit_area="inside"
        )
        # check the missing timestami individual to determine the gap duration
        for timestamp in df.index[missing]:
            # find the closest before the missing value
            before = df.index[df.index < timestamp]
            # the opposite here with after the missing value
            after = df.index[df.index > timestamp]

            # only calculate it if the gap is between the two values.
            if len(before) and len(after):
                gap = after[0] - before[-1]

                # and if the gap is 100 milliseconds or less
                if gap <= 0.100:
                    df.loc[timestamp, column] = interpolated.loc[timestamp]

    # reset the timestamp index and make it a regular colum
    df = df.reset_index()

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
    viewing_distance = 0.600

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

    # Pupil preprocessing: remove blink artifacts, interpolate, then baseline-correct per trial (subtract trial mean or divide by trial mean) — raw pupil size varies with luminance.
    # Detect blinks using eye validity and pupil measurements

    # # Detect potential blinks using eye validity flags and pupil measurements
    df["blink"] = (
        (df["validity_left"] != 1)
        | (df["validity_right"] != 1)
        | (df["eyeleft.pupildiameter"].isna())
        | (df["eyeright.pupildiameter"].isna())
        | (df["eyeleft.pupildiameter"] <= 0)
        | (df["eyeright.pupildiameter"] <= 0)
    )

    # Label blink events
    df.loc[df["blink"], "event"] = "blink"

    # Remove pupil measurements during blinks
    # Set these values to NaN so they do not affect pupil calculations
    df.loc[df["blink"], [
        "eyeleft.pupildiameter",
        "eyeright.pupildiameter"
    ]] = np.nan

    # Calculate mean pupil diameter across left and right eye, by whatever eye mesure data is available
    df["pupil_mean"] = df[
        ["eyeleft.pupildiameter", "eyeright.pupildiameter"]
    ].mean(axis=1)

    # Interpolate missing pupil measurements within each recording
    # Linear interpolation estimates missing values between surrounding valid samples
    df["pupil_interpolated"] = df.groupby("source_file")["pupil_mean"].transform(
        lambda x: x.interpolate(method="linear", limit_area="inside")
    )

    # Baseline correction per file
    # the average pupil diameter for each recording is calculated
    baseline = df.groupby("source_file")["pupil_interpolated"].transform("mean")

    # subtract the baseline from each pupil measurement
    # Positive values indicate pupil dilation relative to the baseline
    df["pupil_corrected"] = df["pupil_interpolated"] - baseline

    # Divide pupil measurements by the baseline
    # Positive value = pupil is larger than baseline. Zero = pupil is equal to baseline. Negative value = pupil is smaller than baseline.
    df["pupil_relative"] = (
        df["pupil_interpolated"] / baseline.replace(0, np.nan)
    )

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

    # Save preprocessed data
    filename = os.path.splitext(os.path.basename(file))[0]

    output_path = os.path.join(
        output_folder,
        f"{filename}_preprocessed.csv"
    )

    df.to_csv(output_path, index=False)

print(f"Saved: {output_path}")
print(f"Remaining samples: {len(df):,}")

print("\nAll preprocessing completed!")
print(f"Successfully processed {len(csv_files)} CSV files.")

# wow 300 lines, this could be split up into seperate files