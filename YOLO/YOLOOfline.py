
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev

import cv2
import torch
from ultralytics import YOLO

#Window Sliding variables
WINDOW_SIZE = 5.0
WINDOW_OVERLAP = 0.5
MIN_VALID_RATIO = 0.5

#Running YOLO with the videos, set to true of false.
RUN_YOLO = False

# Configuration
IMAGE_SIZE = 1920
CONFIDENCE = 0.05
DEVICE = 0 if torch.cuda.is_available() else "cpu"

PARTICIPANT = 7


#File Path setup, so everyone can access files without any change needed.
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"
VIDEO_PATH = BASE_DIR / "Videos" / f"Participant_{PARTICIPANT}.mp4"
GAZE_PATH = BASE_DIR / "RawData" / "GazeData" / f"Participant_{PARTICIPANT}_GZ"
OUTPUT_PATH = BASE_DIR / "Results" / "AOI" / f"Participant_{PARTICIPANT}_AOI.csv"

# Synchronization offset in seconds
GAZE_OFFSET_SECONDS = 0.0

# Display video while processing
SHOW_VIDEO = True


# Check if a value is a valid number
def number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


# Load recorded gaze data
def load_gaze_data(path):

    samples = []


    with path.open(encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            sample = json.loads(line)

            if sample.get("type") == "gaze":

                samples.append({
                    "timestamp": sample.get("timestamp"),
                    "gaze2d": (sample.get("data") or {}).get("gaze2d")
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
        return "invalid", None, None, None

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

        return best[4], px, py, best[5]

    return "none", px, py, None

def calculate_dwells(rows, duration):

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

        # Restrict intervals to the analysed recording.
        t = samples[i]["timestamp"] + GAZE_OFFSET_SECONDS
        if 0 < dt <= 0.1:
            dt = max(0.0, min(t + dt, duration) - max(t, 0.0))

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

            if current_aoi in ("Robot", "TV"):
                if dwell_duration > 0:
                    dwells.append({
                        "aoi": current_aoi,
                        "duration": dwell_duration
                    })

            current_aoi = None
            dwell_duration = 0.0

    # Storing the final dwell
    if current_aoi in ("Robot", "TV") and dwell_duration > 0:

        dwells.append({
            "aoi": current_aoi,
            "duration": dwell_duration
        })

    return dwells

def export_dwells(rows, duration, partial=False):
    dwells = calculate_dwells(rows, duration)

    dwell_output = (
        BASE_DIR / "Results" / "Dwell" / f"Participant_{PARTICIPANT}_Dwell_Summary.csv"
    )

    if partial:
        dwell_output = dwell_output.with_name(dwell_output.stem + "_partial.csv")

    dwell_output.parent.mkdir(parents=True, exist_ok=True)

    with dwell_output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "AOI",
            "Number of dwells",
            "Total dwell time",
            "Mean dwell duration",
            "Percentage dwell time"
        ])

        for aoi in ("Robot", "TV"):

            durations = [
                dwell["duration"]
                for dwell in dwells
                if dwell["aoi"] == aoi
            ]

            count = len(durations)

            total_dwell = sum(durations)

            mean_dwell = total_dwell / count if count else 0

            pdt = total_dwell / duration * 100 if duration else 0

            writer.writerow([
                aoi,
                count,
                round(total_dwell, 3),
                round(mean_dwell, 3),
                round(pdt, 2)
            ])

    print(f"Saved dwell statistics to {dwell_output}")

def create_sliding_windows(rows, duration):

    windows = []

    step = WINDOW_SIZE * (1 - WINDOW_OVERLAP)

    start = 0.0
    window_id = 1

    # Only generate complete windows
    while start + WINDOW_SIZE <= duration:

        end = start + WINDOW_SIZE

        # Select gaze samples inside the window
        window_samples = [
            row for row in rows
            if number(row["timestamp"])
            and start <= row["timestamp"] + GAZE_OFFSET_SECONDS < end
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

        robot_ratio = None
        tv_ratio = None
        none_ratio = None

        dominant_aoi = "unknown"

        if valid_count > 0 and valid_ratio >= MIN_VALID_RATIO:

            robot_ratio = counts["Robot"] / valid_count
            tv_ratio = counts["TV"] / valid_count
            none_ratio = counts["none"] / valid_count

            # Determine dominant AOI using strict majority
            dominant, count = counts.most_common(1)[0]

            if count / valid_count > 0.5:
                dominant_aoi = dominant
            else:
                dominant_aoi = "mixed"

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
        })

        start += step
        window_id += 1

    return windows



def export_windows(rows, duration, partial=False):

    windows = create_sliding_windows(rows, duration)

    output = (
        BASE_DIR / "Results" / "SlidingWindows" /
        f"Participant_{PARTICIPANT}_Windows.csv"
    )

    if partial:
        output = output.with_name(
            output.stem + "_partial.csv"
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not windows:
        print("No complete windows available")
        return

    # Export individual sliding windows
    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(windows[0].keys())
        )

        writer.writeheader()
        writer.writerows(windows)

    print(f"Saved {len(windows)} windows to {output}")

    # Counter for sliding windows
    window_counts = Counter(
        window["dominant_aoi"] for window in windows
    )

    summary_output = output.with_name(
        output.stem + "_Summary.csv"
    )

    # Export sliding window summary
    with summary_output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "AOI",
            "Window count",
            "Percentage"
        ])

        for aoi in ("Robot", "TV", "none", "mixed", "unknown"):

            count = window_counts[aoi]
            percentage = count / len(windows) * 100

            writer.writerow([
                aoi,
                count,
                round(percentage, 2)
            ])

    print(f"Saved window summary to {summary_output}")


def export_confidence(rows, partial=False):

    # Define the output path for the confidence statistics
    confidence_output = (
        BASE_DIR / "Results" / "Confidence" /
        f"Participant_{PARTICIPANT}_Confidence_Summary.csv"
    )

    # Rename the output file if partially processed
    if partial:
        confidence_output = confidence_output.with_name(
            confidence_output.stem + "_partial.csv"
        )

    # Create the Confidence directory if it does not exist
    confidence_output.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Open the CSV file and initialize the writer
    with confidence_output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        # Define column headers
        writer.writerow([
            "AOI",
            "Number of samples",
            "Mean confidence",
            "Median confidence",
            "Minimum confidence",
            "Maximum confidence",
            "Standard deviation"
        ])

        # Calculate confidence statistics separately for each AOI
        for aoi in ("Robot", "TV"):

            # Extract confidence scores belonging to the current AOI
            scores = [
                float(row["confidence"])
                for row in rows
                if row["aoi_id"] == aoi
                and row["confidence"] not in (None, "")
            ]

            # Count the number of confidence scores
            count = len(scores)

            # Calculate and export confidence statistics
            writer.writerow([
                aoi,
                count,
                round(mean(scores), 4) if count else "",
                round(median(scores), 4) if count else "",
                round(min(scores), 4) if count else "",
                round(max(scores), 4) if count else "",
                round(stdev(scores), 4) if count > 1 else ""
            ])

    print(f"Saved confidence statistics to {confidence_output}")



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

        export_windows(rows, duration)

        export_dwells(rows, duration)

        export_confidence(rows)

        return

    # Check that all required files exist
    for path in (MODEL_PATH, VIDEO_PATH, GAZE_PATH):

        if not path.is_file():
            raise FileNotFoundError(path)

    # The rest of your existing main function continues here

    # Check that all required files exist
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
            "confidence": None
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
                aoi, px, py, confidence = map_gaze(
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
                    confidence=confidence
                )

                current = aoi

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
            "confidence"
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


if __name__ == "__main__":
    main()
