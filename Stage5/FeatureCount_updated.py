import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

# Locate the project root relative to this script's location.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directories containing the input samples, sliding windows, and the output feature files.
SAMPLE_DIR = PROJECT_ROOT / 'Stage 3' / 'Stage3Data'
WINDOW_DIR = PROJECT_ROOT / 'Stage 3' / 'Windows'
OUTPUT_DIR = PROJECT_ROOT / "Stage5" / "NewStage5Data"

# Time adjustment applied to gaze timestamps.
# This offset must match the one used in YOLOOfline.py.
GAZE_OFFSET_SECONDS = 0.0

# Maximum allowed time difference between consecutive samples.
# Larger gaps are treated as breaks between events.
MAX_GAP = 0.1


def prepare_samples(df):
    # Sort samples by timestamp and reset the DataFrame index.
    df = df.sort_values('timestamp').reset_index(drop=True).copy()

    # Remove samples with non-finite timestamps.
    df = df[np.isfinite(df.timestamp)].copy()

    # Apply the configured time offset to the timestamps.
    df['time'] = df.timestamp + GAZE_OFFSET_SECONDS

    # Calculate the time difference between consecutive samples.
    dt = df.time.diff()

    # Assign a new event ID whenever:
    # - The event type changes.
    # - The time gap exceeds MAX_GAP.
    # - The timestamps are not increasing.
    df['event_id'] = (
        df.event.ne(df.event.shift()) |
        (dt > MAX_GAP) |
        (dt <= 0)
    ).cumsum()

    # Store the timestamp of the next sample.
    # This is used later to calculate event durations.
    df['next_time'] = df.time.shift(-1)

    return df


def stats(values, operation):
    """
    Calculate a statistical measure while safely handling
    missing or empty data.

    Parameters:
        values: Input values.
        operation: Name of the pandas statistical method
                   to apply, e.g. 'mean', 'max', or 'std'.

    Returns:
        The calculated statistic as a float, or NaN if
        there are no valid values.
    """

    # Convert input to a numeric Series and remove missing values.
    values = pd.Series(values, dtype=float).dropna()

    # Apply the requested operation if data is available.
    return float(getattr(values, operation)()) if len(values) else np.nan


def extract_features(samples, start, end, window):
    """
    Extract eye-tracking features for a single sliding window.

    Features include:
    - Fixation counts and durations.
    - Saccade counts, rates, velocities, and amplitudes.
    - Fixation dispersion.
    - Blink frequency.
    - Pupil measurements and pupil slope.
    - Areas of interest (AOI) transitions and returns.
    - Dominant task within the window.
    """

    # Calculate the duration of the sliding window in seconds.
    duration = end - start

    # Select samples whose timestamps fall inside the window.
    # The start is included, while the end is excluded.
    w = samples[(samples.time >= start) & (samples.time < end)]

    # -----------------------------------------------------
    # Calculate time intervals within the sliding window
    # -----------------------------------------------------

    intervals = samples.copy()

    # Calculate the time between each sample and its successor.
    dt = intervals.next_time - intervals.time

    # Calculate the portion of each sample interval that overlaps with the current window.
    # np.minimum and np.maximum clip intervals to the window boundaries, ensuring that only time inside the current window is counted.
    intervals['seconds'] = (
        np.minimum(intervals.next_time, end) -
        np.maximum(intervals.time, start)
    ).clip(lower=0).where(
        (dt > 0) & (dt <= MAX_GAP), 0
    ).fillna(0)

    # Keep only intervals with a positive duration.
    intervals = intervals[intervals.seconds > 0]

    # Dictionary used to store all extracted features (key-value pairs).
    f = {}

    # Identify valid gaze samples, excluding blinks.
    usable = w[w.gaze_valid & ~w.blink]

    # Identify valid fixation intervals, also excluding blinks.
    fix = intervals[
        (intervals.event == 'fixation') &
        intervals.gaze_valid &
        ~intervals.blink
    ]

    # -----------------------------------------------------
    # Fixation features for individual areas of interest
    # -----------------------------------------------------

    # Calculate fixation features separately for the Robot and TV areas of interest.
    for aoi in ('Robot', 'TV'):
        prefix = aoi.lower() # lower() convert string to all lovercase

        # Sum fixation durations for each individual event.
        durations = (
            fix[fix.aoi_id == aoi]
            .groupby('event_id')
            .seconds.sum()
        )

        # Number of fixation events within the AOI.
        f[prefix+'_fixation_count'] = len(durations)

        # Total time spent fixating on the AOI.
        f[prefix+'_total_fixation_duration'] = durations.sum()

        # Average duration of an individual fixation.
        f[prefix+'_mean_fixation_duration'] = (
            durations.mean() if len(durations) else np.nan
        )

        # Retrieve the dwell durations recorded in the corresponding window.
        # The number of entries represents the number of visits.
        raw = window.get(prefix+'_dwell_durations')

        f[prefix+'_visit_count'] = (
            len(json.loads(raw)) if pd.notna(raw) else np.nan
        )

    # -----------------------------------------------------
    # Saccade features
    # -----------------------------------------------------

    # Group valid saccade samples by their event IDs.
    saccades = usable[usable.event == 'saccade'].groupby('event_id')

    # Total number of individual saccade events.
    f['saccade_count'] = saccades.ngroups

    # Number of saccades per second within the window.
    f['saccade_rate'] = saccades.ngroups / duration

    # Calculate the mean velocity for each saccade event, followed by the average across all saccades.
    f['mean_saccade_velocity'] = stats(
        saccades.velocity.mean(), 'mean'
    )

    # Find the maximum observed saccade velocity.
    f['max_saccade_velocity'] = stats(
        usable.loc[usable.event == 'saccade', 'velocity'], 'max'
    )

    # Calculate the amplitude of each saccade using the displacement between its first and last observed samples.
    # np.hypot calculates the Euclidean distance in the horizontal and vertical gaze angle dimensions.
    amps = [
        np.hypot(
            g.angle_x.iloc[-1] - g.angle_x.iloc[0],
            g.angle_y.iloc[-1] - g.angle_y.iloc[0]
        )
        for _, g in saccades if len(g) >= 2
    ]

    # Average and maximum saccade amplitude.
    f['mean_saccade_amplitude'] = stats(amps, 'mean')
    f['max_saccade_amplitude'] = stats(amps, 'max')

    # -----------------------------------------------------
    # Fixation dispersion features
    # -----------------------------------------------------

    # Calculate the standard deviation of horizontal and vertical gaze angles for each fixation event.
    dispersion = (
        usable[usable.event == 'fixation']
        .groupby('event_id')[['angle_x', 'angle_y']]
        .std()
    )

    # Combine horizontal and vertical dispersion using the Euclidean distance.
    disp = np.hypot(dispersion.angle_x, dispersion.angle_y)

    # Calculate mean and maximum fixation dispersion.
    f['mean_fixation_dispersion'] = stats(disp, 'mean')
    f['max_fixation_dispersion'] = stats(disp, 'max')

    # -----------------------------------------------------
    # Overall fixation features
    # -----------------------------------------------------

    # Sum valid fixation intervals belonging to each event.
    all_fix = fix.groupby('event_id').seconds.sum()

    # Number of fixation events across all AOIs.
    f['fixation_count'] = len(all_fix)

    # Average duration of a fixation event.
    f['mean_fixation_duration'] = stats(all_fix, 'mean')

    # Total time spent fixating during the window.
    f['total_fixation_duration'] = all_fix.sum()

    # -----------------------------------------------------
    # Blink features
    # -----------------------------------------------------

    # Count unique blink events rather than individual samples belonging to the same blink (each event have unique id).
    f['blink_count'] = w.loc[w.blink, 'blink_number'].nunique()

    # Calculate the number of blinks per second.
    f['blink_rate'] = f['blink_count'] / duration

    # -----------------------------------------------------
    # Pupil features
    # -----------------------------------------------------

    # Extract pupil measurements from non-blink samples.
    pupil = w.loc[~w.blink, 'pupil_mean']

    # Calculate average and standard deviation of pupil size.
    f['pupil_mean'] = stats(pupil, 'mean')
    f['pupil_std'] = stats(pupil, 'std')

    # Find the maximum corrected pupil dilation.
    f['max_pupil_dilation'] = stats(
        w.loc[~w.blink, 'pupil_corrected'], 'max'
    )

    # Calculate the linear slope of corrected pupil size over time using a first-degree polynomial fit.
    # Subtracting the window start makes time relative to the beginning of the current window.
    p = w[['time', 'pupil_corrected']].dropna()

    f['pupil_slope'] = (
        float(np.polyfit(
            p.time - start,
            p.pupil_corrected,
            1
        )[0])
        if p.time.nunique() > 1 else np.nan
    )

    # -----------------------------------------------------
    # AOI transition and return features
    # -----------------------------------------------------

    # Store transitions between consecutive AOIs.
    transitions = []

    # Keep track of the previously observed AOI and timestamp.
    previous = None
    previous_time = None

    # Track whether the participant has previously looked at the Robot during the current window.
    seen_robot = False

    # Count how often gaze returns to the Robot after previously looking at it.
    returns = 0

    # Iterate through the gaze samples in chronological order.
    for row in w.itertuples():
        aoi = row.aoi_id

        # Ignore invalid gaze samples, blinks, and AOIs outside the three categories of interest.
        # Reset the previous observation to avoid counting transitions across invalid periods.
        if (
            aoi not in ('Robot', 'TV', 'none') or
            not row.gaze_valid or
            row.blink
        ):
            previous = previous_time = None
            continue

        # If there is no previous valid observation, or the time difference is invalid or too large, start a new sequence without counting a transition.
        if (
            previous_time is None or
            not 0 < row.time - previous_time <= MAX_GAP
        ):
            previous = None

        # Record a transition whenever the AOI changes.
        if previous is not None and aoi != previous:
            transitions.append((previous, aoi))

            # Count a return whenever gaze moves back to the Robot after the Robot has already been observed.
            if aoi == 'Robot' and seen_robot:
                returns += 1

        # Update the flag once the Robot has been observed.
        if aoi == 'Robot':
            seen_robot = True

        # Store the current AOI and timestamp for the next iteration.
        previous, previous_time = aoi, row.time

    # Total number of transitions between AOIs.
    f['aoi_transitions'] = len(transitions)

    # -----------------------------------------------------
    # AOI transition entropy
    # -----------------------------------------------------

    # Count how often each unique transition occurs.
    probabilities = np.array(
        list(Counter(transitions).values()),
        dtype=float
    )

    # Convert transition counts into probabilities.
    if len(probabilities):
        probabilities /= probabilities.sum()

    # Calculate Shannon entropy (base 2) to measure the diversity of observed AOI transitions.
    # Higher values indicate a more varied distribution of transitions.
    f['transition_entropy'] = float(
        -np.sum(probabilities * np.log2(probabilities))
    )

    # Number of returns to the Robot AOI.
    f['robot_return_count'] = returns

    # Calculate Robot returns per second.
    f['robot_return_rate'] = returns / duration

    # -----------------------------------------------------
    # Handle windows with unknown dominant AOI
    # -----------------------------------------------------

    # If the dominant AOI is unknown, AOI-specific features cannot be considered reliable.
    # Set the relevant features to NaN.
    if window.get('dominant_aoi') == 'unknown':
        for key in list(f):
            if key.startswith((
                'robot_', 'tv_', 'aoi_', 'transition_'
            )):
                f[key] = np.nan

    # -----------------------------------------------------
    # Handle windows without usable gaze samples
    # -----------------------------------------------------

    # If no valid, non-blink gaze samples are available, set gaze-dependent features to NaN.
    # Blink and pupil features are retained separately, as are the AOI visit counts.
    if usable.empty:
        for key in list(f):
            if not key.startswith((
                'blink_', 'pupil_', 'max_pupil',
                'robot_visit', 'tv_visit'
            )):
                f[key] = np.nan

    # -----------------------------------------------------
    # Determine the dominant task
    # -----------------------------------------------------

    # Count the occurrences of each task within the window.
    tasks = w["task"].dropna().value_counts() # value_counts() sorts the results in descending order of frequency.

    # Assign the most frequently observed task.
    # If no task information is available, label it unknown.
    f["task"] = tasks.index[0] if not tasks.empty else "unknown"

    return f


def process_participant(sample_path, window_path, output_path):
    """
    Process all sliding windows for one participant.

    Reads the participant's gaze samples and window metadata,
    extracts features for each window, and saves the resulting
    feature dataset as a CSV file.
    """

    # Load and prepare the participant's gaze samples.
    samples = prepare_samples(pd.read_csv(sample_path))

    # Load the corresponding sliding window definitions.
    windows = pd.read_csv(window_path)

    # Convert timestamps to a NumPy array for efficient searching when identifying samples within each window.
    times = samples.time.to_numpy()

    # Store the extracted features for each window.
    results = []

    # Process each sliding window individually.
    for window in windows.to_dict('records'):

        # Retrieve the start and end timestamps.
        start, end = window['start_time'], window['end_time']

        # Find the sample indices corresponding to the start and end of the current window.
        # searchsorted identifies insertion positions in the chronologically sorted timestamp array.
        left, right = np.searchsorted(times, [start, end])

        # Verify that the number of samples matches the sample count recorded in the window metadata.
        # This helps detect timestamp or offset mismatches.
        if right - left != window['total_samples']:
            raise ValueError(
                f'{sample_path.name}: sample count mismatch '
                f'in window {window["window_id"]}; '
                f'check timestamps and offset'
            )

        # Include one sample before and after the window, when available.
        # These neighbouring samples help calculate intervals that overlap the window boundaries correctly.
        nearby = samples.iloc[
            max(0, left - 1):min(len(samples), right + 1)
        ]

        # Extract all features for the current window.
        results.append(
            extract_features(nearby, start, end, window)
        )

    # Combine the original window metadata with the newly extracted features into one DataFrame.
    result = pd.concat(
        [windows, pd.DataFrame(results)],
        axis=1
    )

    # Create the output directory if it does not already exist.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the completed feature dataset as a CSV file.
    result.to_csv(output_path, index=False)

    # Print a summary of the processed output.
    print(
        f'{output_path.name}: '
        f'{result.shape[0]} windows, '
        f'{result.shape[1]} columns'
    )

    return result


def main():
    """
    Main execution function.

    Finds all participant window files and processes each
    participant using the corresponding gaze sample file.
    """

    # Find all CSV files containing sliding window definitions.
    paths = sorted(
        WINDOW_DIR.glob('Participant_*_Windows.csv')
    )

    # Stop execution if no participant window files are found.
    if not paths:
        raise FileNotFoundError(
            f'No window CSVs in {WINDOW_DIR}'
        )

    # Process each participant individually.
    for path in paths:

        # Extract the participant identifier from the filename.
        participant = path.name.removesuffix('_Windows.csv')

        # Construct the corresponding input and output paths.
        process_participant(
            SAMPLE_DIR / f'{participant}_GZ_AOI.csv',
            path,
            OUTPUT_DIR / f'{participant}_Features.csv'
        )


# Run the main function only when this script is executed directly, rather than when it is imported as a module.
if __name__ == '__main__':
    main()