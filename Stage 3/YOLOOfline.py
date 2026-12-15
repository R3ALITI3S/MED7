
import csv
import json
import math
import pandas as pd
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev
from bisect import bisect_left

import cv2
import torch
from ultralytics import YOLO

#Window Sliding configuration
WINDOW_SIZE = 5.0 #duration of each window in seconds
WINDOW_OVERLAP = 0.5 #Overlap in procentage.
MIN_VALID_RATIO = 0.5 #Minimum usable gaze fraction for AOI and dwell features

#True processes the video, False reuses the saved AOI.CSV
RUN_YOLO = False

# Configuration
IMAGE_SIZE = 1920
CONFIDENCE = 0.05
DEVICE = 0 if torch.cuda.is_available() else "cpu"

PARTICIPANT = 12


# File paths
BASE_DIR = Path(__file__).resolve().parent.parent
STAGE3_DIR = BASE_DIR / "Stage 3"
MODEL_PATH = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"
VIDEO_PATH = STAGE3_DIR / "Videos" / f"Participant_{PARTICIPANT}.mp4"
GAZE_PATH = BASE_DIR / "Stage2-data" / f"Participant_{PARTICIPANT}_GZ_preprocessed.csv"
OUTPUT_PATH = STAGE3_DIR / "AOI" / f"Participant_{PARTICIPANT}_AOI.csv"
DATASET_PATH = STAGE3_DIR / "Stage3Data" / f"Participant_{PARTICIPANT}_GZ_AOI.csv"


# Synchronization offset in seconds
GAZE_OFFSET_SECONDS = 0.0

# Display video while processing
SHOW_VIDEO = False

# Check if a value is a valid number
def number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )

# Load preprocessed gaze data
def load_gaze_data(path):

    df = pd.read_csv(path)

    samples = []

    for row in df.itertuples(index=False):

        samples.append({
            "timestamp": row.timestamp,
            "gaze2d": [row.gaze2d_x, row.gaze2d_y]
        })

    return samples

# Extract valid gaze coordinates
def gaze_coordinates(sample):

    gaze = sample["gaze2d"]

    if (
        isinstance(gaze, (list, tuple))
        and len(gaze) == 2
        and all(number(v) for v in gaze)
    ):
        return gaze[0], gaze[1]

    return None, None

# Map gaze coordinates to a detected AOI
def map_gaze(sample, boxes, width, height):

    gx, gy = gaze_coordinates(sample)

    if gx is None or not (0 <= gx < 1 and 0 <= gy < 1):
        return "invalid", None, None, None, None

    # Convert normalized coordinates to pixels
    px = gx * width
    py = gy * height

    # Find bounding boxes containing the gaze point
    matches = [
        b for b in boxes
        if b[0] <= px < b[2]
        and b[1] <= py < b[3]
    ]

    # Select the highest-confidence detection
    # if multiple bounding boxes overlap
    if matches:

        best = max(matches, key=lambda b: b[5])

        return best[4], px, py, best[5], best[:4]

    return "none", px, py, None, None

# Calculate continuous dwell duration for each gaze sample
def calculate_sample_dwells(rows):

    dwell_id = 0
    dwell_duration = 0.0
    previous_aoi = None
    previous_timestamp = None

    for row in rows:

        aoi = row["aoi_id"]
        timestamp = row["timestamp"]

        row["dwell_id"] = None
        row["dwell_duration"] = None

        # Reset dwell if gaze is outside a detected AOI
        if aoi not in ("Robot", "TV") or not number(timestamp):

            previous_aoi = None
            previous_timestamp = None
            dwell_duration = 0.0

            continue

        # Calculate time since the previous sample
        dt = (
            timestamp - previous_timestamp
            if previous_timestamp is not None else 0.0
        )

        # Start a new dwell if the AOI changes
        # or the time gap is too large
        if aoi != previous_aoi or not 0 < dt <= 0.1:

            dwell_id += 1
            dwell_duration = 0.0

        else:

            dwell_duration += dt

        # Store dwell information
        row["dwell_id"] = dwell_id
        row["dwell_duration"] = round(dwell_duration, 6)

        previous_aoi = aoi
        previous_timestamp = timestamp

    return rows

# Calculate continuous Robot and TV dwell intervals.
def calculate_dwells(rows, window_start, window_end):

    dwells = []
    current_aoi = None
    dwell_duration = 0.0

    # Sort samples chronologically
    samples = sorted(
        (row for row in rows if number(row["timestamp"])),
        key=lambda row: row["timestamp"]
    )

    for i in range(len(samples) - 1):

        aoi = samples[i]["aoi_id"]

        # Time between consecutive gaze samples
        dt = (
            samples[i + 1]["timestamp"]
            - samples[i]["timestamp"]
        )

        # Restrict dwell duration to the sliding window.
        t = samples[i]["timestamp"] + GAZE_OFFSET_SECONDS

        if 0 < dt <= 0.1:
            dt = max(
                0.0,
                min(t + dt, window_end) - max(t, window_start)
            )

        # End the current dwell if the AOI changes
        if aoi != current_aoi:

            if current_aoi in ("Robot", "TV"):
                if dwell_duration > 0:
                    dwells.append({
                        "aoi": current_aoi,
                        "duration": dwell_duration
                    })

            current_aoi = aoi
            dwell_duration = 0.0

        # Accumulate dwell duration
        if aoi in ("Robot", "TV") and 0 < dt <= 0.1:

            dwell_duration += dt

        else:
            # Continue the dwell while gaze remains within the same AOI.
            # End the dwell if gaze leaves the AOI or the time gap is too large.
            if current_aoi in ("Robot", "TV"):
                if dwell_duration > 0:
                    dwells.append({
                        "aoi": current_aoi,
                        "duration": dwell_duration
                    })

            current_aoi = None
            dwell_duration = 0.0

    # Save the last dwell, which may not have ended with an AOI change.
    if current_aoi in ("Robot", "TV") and dwell_duration > 0:

        dwells.append({
            "aoi": current_aoi,
            "duration": dwell_duration
        })

    return dwells



def calculate_dwell_features(dwells, window_duration):
    """Extract dwell durations and statistics for each AOI."""
    features = {}

    for aoi in ("Robot", "TV"):
        prefix = aoi.lower()

        durations = [
            dwell["duration"]
            for dwell in dwells
            if dwell["aoi"] == aoi
        ]

        total_dwell = sum(durations)

        # Calculate the proportion of time spent within the AOI
        dwell_ratio = total_dwell / window_duration

        features.update({
            f"{prefix}_dwell_durations": json.dumps(
                [round(d, 4) for d in durations]
            ),
            f"{prefix}_total_dwell": round(total_dwell, 4),
            f"{prefix}_mean_dwell": round(mean(durations), 4) if durations else 0,
            f"{prefix}_dwell_ratio": round(dwell_ratio, 4)
        })

    return features


def calculate_confidence_features(rows):
    """Extract gaze-associated YOLO confidence statistics for each AOI."""
    features = {}

    for aoi in ("Robot", "TV"):
        prefix = aoi.lower()

        # Only use detection scores associated with gaze on this AOI.
        scores = [
            float(row["confidence"])
            for row in rows
            if row["aoi_id"] == aoi
            and row["confidence"] not in (None, "")
        ]

        features.update({
            f"{prefix}_mean_confidence": round(mean(scores), 4) if scores else None,
            f"{prefix}_median_confidence": round(median(scores), 4) if scores else None,
            f"{prefix}_min_confidence": round(min(scores), 4) if scores else None,
            f"{prefix}_max_confidence": round(max(scores), 4) if scores else None
        })

    return features

# Divide the gaze data into overlapping time windows.
# Calculate AOI ratios, dwell durations and confidence for each window.
def create_sliding_windows(rows, duration):

    windows = []

    # Sort valid timestamps chronologically
    samples = sorted(
        (row for row in rows if number(row["timestamp"])),
        key=lambda row: row["timestamp"]
    )

    timestamps = [
        row["timestamp"] + GAZE_OFFSET_SECONDS
        for row in samples
    ]

    # Calculate how far the window moves each time.
    step = WINDOW_SIZE * (1 - WINDOW_OVERLAP)
    start = 0.0
    window_id = 1

    # Only generate complete windows
    while start + WINDOW_SIZE <= duration:
        end = start + WINDOW_SIZE

        # Find the indices of the window boundaries
        left = bisect_left(timestamps, start)
        right = bisect_left(timestamps, end)

        # Select gaze samples inside the window
        window_samples = samples[left:right]

        # Include neighbouring samples for dwell calculation
        dwell_samples = samples[
            max(0, left - 1):min(len(samples), right + 1)
        ]

        # Keep usable gaze samples
        valid_samples = [
            row for row in window_samples
            if row["aoi_id"] in ("Robot", "TV", "none")
        ]

        total_count = len(window_samples)
        valid_count = len(valid_samples)

        counts = Counter(
            row["aoi_id"] for row in valid_samples
        )

        valid_ratio = (
            valid_count / total_count if total_count else 0
        )

        # Only calculate AOI ratios if there are enough valid gaze samples.
        robot_ratio = None
        tv_ratio = None
        none_ratio = None
        dominant_aoi = "unknown"
        if valid_count > 0 and valid_ratio >= MIN_VALID_RATIO:
            # Normalize AOI counts by usable samples, not all samples.
            robot_ratio = counts["Robot"] / valid_count
            tv_ratio = counts["TV"] / valid_count
            none_ratio = counts["none"] / valid_count

            # Determine dominant AOI using strict majority
            dominant, count = counts.most_common(1)[0]

            if count / valid_count > 0.5:
                dominant_aoi = dominant
            else:
                dominant_aoi = "mixed"

        # Calculate individual dwell durations
        dwells = calculate_dwells(dwell_samples, start, end)

        # Extract dwell and confidence features
        dwell_features = calculate_dwell_features(dwells, end - start)
        confidence_features = calculate_confidence_features(window_samples)

        # Mark dwell statistics as missing when gaze validity is insufficient
        if dominant_aoi == "unknown":
            dwell_features = dict.fromkeys(dwell_features, None)
        # Combine metadata and all extracted features into one CSV row per window.
        windows.append({
            "participant_id": PARTICIPANT,
            "window_id": window_id,
            "start_time": start,
            "end_time": end,
            "total_samples": total_count,
            "valid_samples": valid_count,
            "valid_ratio": valid_ratio,
            "robot_ratio": robot_ratio,
            "tv_ratio": tv_ratio,
            "none_ratio": none_ratio,
            "dominant_aoi": dominant_aoi,
            **dwell_features,
            **confidence_features
        })

        start += step
        window_id += 1

    return windows

# Save all sliding window data for the participant to a CSV file.
def export_dataset(rows, duration, partial=False):
    windows = create_sliding_windows(rows, duration)

    if not windows:
        print("No complete windows available")
        return

    output = (
            STAGE3_DIR / "Windows"/
            f"Participant_{PARTICIPANT}_Windows.csv"
    )
    # Keep incomplete processing results separate from complete exports.
    if partial:
        output = output.with_name(
            output.stem + "_partial.csv"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(windows[0].keys())
        )

        writer.writeheader()
        writer.writerows(windows)
    print(f"Saved {len(windows)} windows to {output}")
    print(f"Total features and metadata columns: {len(windows[0])}")

# Combine Stage 2 data with Stage 3 features
def export_combined_dataset(rows, partial=False):

    # Calculate dwell for each gaze sample
    calculate_sample_dwells(rows)

    # Load Stage 2 data
    stage2_df = pd.read_csv(GAZE_PATH)

    # Convert Stage 3 data into a DataFrame
    stage3_df = pd.DataFrame(rows)

    # Check that both datasets contain the same number of samples
    if len(stage2_df) != len(stage3_df):
        raise ValueError("Stage 2 and Stage 3 sample counts do not match")

    # Check that timestamps and sample indices match
    if stage3_df["sample_index"].astype(int).tolist() != list(range(len(stage2_df))):
        raise ValueError("Sample indices do not match")

    if not all(
        math.isclose(a, b, rel_tol=0, abs_tol=0.000001)
        for a, b in zip(stage2_df["timestamp"], stage3_df["timestamp"])
    ):
        raise ValueError("Stage 2 and Stage 3 timestamps do not match")

    # Select the new Stage 3 features
    features = [
        "aoi_id",
        "confidence",
        "aoi_x1",
        "aoi_y1",
        "aoi_x2",
        "aoi_y2",
        "dwell_id",
        "dwell_duration"
    ]

    # Combine the datasets column by column
    combined_df = pd.concat(
        [stage2_df, stage3_df[features]],
        axis=1
    )

    # Determine output path
    output = DATASET_PATH

    if partial:
        output = output.with_name(output.stem + "_partial.csv")

    # Save the combined dataset
    output.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output, index=False)

    print(f"Saved combined dataset to {output}")
    print(f"Total samples: {len(combined_df)}")
    print(f"Total columns: {len(combined_df.columns)}")

# Use cached AOI data or run YOLO on the video and save the results.
def main():
    # Use previously generated AOI data
    if not RUN_YOLO:

        with OUTPUT_PATH.open(encoding="utf-8") as file:

            rows = list(csv.DictReader(file))

        # Convert CSV timestamps from strings to floats
        for row in rows:
            row["timestamp"] = (
                float(row["timestamp"])
                if row["timestamp"] else None
            )

        # Estimate duration from matched gaze samples
        duration = max(
            (
                row["timestamp"] + GAZE_OFFSET_SECONDS
                for row in rows
                if number(row["timestamp"])
                and row["aoi_id"] != "unmatched"
            ),
            default=0.0
        )

        export_combined_dataset(rows)
        export_dataset(rows, duration)

        return

    # Verify that the required input files exist
    for path in (MODEL_PATH, VIDEO_PATH, GAZE_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    # Load gaze data
    samples = load_gaze_data(GAZE_PATH)

    print(f"Total gaze samples: {len(samples)}")



    # Load YOLO model
    model = YOLO(MODEL_PATH)

    print(f"Device: {DEVICE}")
    print(f"Model task: {model.task}")
    print(f"Model classes: {model.names}")

    # Open recorded video
    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not number(fps) or fps <= 0:
        cap.release()
        raise RuntimeError("Invalid video FPS")
    print(f"Video FPS: {fps}")
    print(f"Total video frames: {total}")
    print(f"Video duration: {total / fps:.3f} seconds")

    # Sort gaze samples by timestamp
    timed = sorted(
        (s["timestamp"] + GAZE_OFFSET_SECONDS, i)
        for i, s in enumerate(samples)
        if number(s["timestamp"])
    )
    # Prepare output rows
    rows = []
    for i, sample in enumerate(samples):

        gx, gy = gaze_coordinates(sample)

        rows.append({
            "sample_index": i,
            "timestamp": sample["timestamp"],
            "gaze_x": gx,
            "gaze_y": gy,
            "frame_index": None,
            "frame_timestamp": None,
            "aoi_id": "unmatched",
            "confidence": None,
            "aoi_x1": None,
            "aoi_y1": None,
            "aoi_x2": None,
            "aoi_y2": None
        })
    pointer = 0
    # Skip gaze samples occurring before the video starts
    while pointer < len(timed) and timed[pointer][0] < 0:
        pointer += 1
    frame_index = 0
    stopped = False
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Calculate the time interval of the current frame
            start = frame_index / fps
            end = (frame_index + 1) / fps
            height, width = frame.shape[:2]
            # Run YOLO object detection
            result = model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                device=DEVICE,
                verbose=False
            )[0]
            # Extract detected bounding boxes
            boxes = []
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                label = result.names[int(box.cls.item())]
                confidence = float(box.conf.item())
                boxes.append(
                    (x1, y1, x2, y2, label, confidence)
                )
            # Draw YOLO detections
            annotated = result.plot() if SHOW_VIDEO else None
            current = "no gaze sample"
            # Synchronize gaze samples with the current video frame
            while pointer < len(timed) and timed[pointer][0] < end:
                t, i = timed[pointer]
                pointer += 1
                if t < start:
                    continue
                # Determine which AOI contains the gaze point
                aoi, px, py, confidence, bbox = map_gaze(
                    samples[i],
                    boxes,
                    width,
                    height
                )
                # Store the classified gaze sample
                rows[i].update(
                    frame_index=frame_index,
                    frame_timestamp=start,
                    aoi_id=aoi,
                    confidence=confidence,
                    aoi_x1=bbox[0] if bbox is not None else None,
                    aoi_y1=bbox[1] if bbox is not None else None,
                    aoi_x2=bbox[2] if bbox is not None else None,
                    aoi_y2=bbox[3] if bbox is not None else None
                )

                # Draw the gaze point
                if SHOW_VIDEO and px is not None:
                    cv2.circle(
                        annotated,
                        (int(px), int(py)),
                        9,
                        (0, 0, 255),
                        -1
                    )
            frame_index += 1
            # Print processing progress
            if frame_index % 250 == 0:
                print(
                    f"Processed {frame_index}/{total} frames"
                )
            # Display annotated video
            '''if SHOW_VIDEO:
                cv2.putText(
                    annotated,
                    f"Time: {start:.3f}s | AOI: {current}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
                cv2.imshow(
                    "Offline YOLO + gaze",
                    annotated
                )
                # Press Q to stop processing
                if cv2.waitKey(1) & 0xFF == ord("q"):

                    stopped = True

                    break'''
    finally:
        # Close video and OpenCV windows
        cap.release()
        cv2.destroyAllWindows()
        # Determine output file
        output = OUTPUT_PATH
        if stopped or frame_index < total:
            output = output.with_name(
                output.stem + "_partial.csv"
            )
        # Create Results folder if it does not exist
        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        # Define CSV columns
        fields = [
            "sample_index",
            "timestamp",
            "gaze_x",
            "gaze_y",
            "frame_index",
            "frame_timestamp",
            "aoi_id",
            "confidence",
            "aoi_x1",
            "aoi_y1",
            "aoi_x2",
            "aoi_y2"
        ]
        # Export classified gaze data
        with output.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fields
            )
            writer.writeheader()
            writer.writerows(rows)
        # Print final summary
        print("=" * 60)
        print(f"Saved {len(rows)} samples to {output}")
        print(f"Processed frames: {frame_index}/{total}")
        print(
            "AOI counts:",
            dict(Counter(row["aoi_id"] for row in rows))
        )
        print("=" * 60)
    partial = stopped or frame_index < total

    export_combined_dataset(rows, partial=partial)

    export_dataset(
        rows,
        frame_index / fps,
        partial=partial
    )
if __name__ == "__main__":
    main()
