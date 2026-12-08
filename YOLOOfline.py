
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


# Configuration
IMAGE_SIZE = 1920
CONFIDENCE = 0.05
DEVICE = 0 if torch.cuda.is_available() else "cpu"

BASE_DIR = Path(__file__).resolve().parent.parent

PARTICIPANT = 8

MODEL_PATH = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"
VIDEO_PATH = BASE_DIR / "Videos" / f"Participant_{PARTICIPANT}.mp4"
GAZE_PATH = BASE_DIR / "RawData" / "GazeData" / f"Participant_{PARTICIPANT}_GZ"
OUTPUT_PATH = BASE_DIR / "Results" / f"Participant_{PARTICIPANT}_AOI.csv"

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


def main():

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
