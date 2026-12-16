
"""
Tobii Glasses 3 + YOLO + Random Forest attention prediction

Uses:
    stage6/random_forest_model.joblib

Does NOT import attention_ml.py.

Random Forest input features, in exact training order:
    fixation_count
    mean_fixation_duration
    mean_fixation_dispersion
    saccade_count
    saccade_rate
    mean_saccade_velocity
    max_saccade_velocity
    mean_saccade_amplitude
    blink_count
    blink_rate
    pupil_mean
    pupil_std
    max_pupil_dilation
    pupil_slope

Attention prediction comes only from the trained Random Forest.
YOLO is used for object detection and gaze/object matching.

This is maybe a cluster fuk, its a mix of The Connection for Glasses and the trained YOLO model in one.
There is probably one better way for doing this.
and all of the other data for the model which needs it.
"""

import asyncio
import csv
import time
import traceback

from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

from ultralytics import YOLO
from g3pylib import connect_to_glasses


 # SETTINGS
 
# Tobii Glasses 3 IP address.
# Change this if your glasses use a different IP.
HOSTNAME = "192.168.75.51"

# YOLO model
YOLO_MODEL_PATH = r"C:\Users\nield\Desktop\GitHub\MED7\runs\detect\train\weights\best.pt"

# Random Forest model
ATTENTION_MODEL_PATH = r"C:\Users\nield\Desktop\GitHub\MED7\Stage6\random_forest_model.joblib"

# YOLO settings
IMAGE_SIZE = 1920
CONFIDENCE = 0.2
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Gaze/object settings
AOI_CLASSES = None
GAZE_PADDING = 0.015
GAZE_MAX_AGE_S = 0.30

# Feature extraction settings
FEATURE_WINDOW_S = 4.0
PREDICTION_INTERVAL_S = 0.5

# These are explicit starting assumptions.
# They must match the definitions used when training your model.
FIXATION_MIN_DURATION_S = 0.10
SACCADE_VELOCITY_THRESHOLD = 1.0

# Recording
LOG_CSV = "attention_log.csv"

# Display
WINDOW_NAME = "Tobii Glasses 3 - YOLO + Random Forest"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

# Exact feature order used during training.
FEATURE_COLUMNS = [
    "fixation_count",
    "mean_fixation_duration",
    "mean_fixation_dispersion",
    "saccade_count",
    "saccade_rate",
    "mean_saccade_velocity",
    "max_saccade_velocity",
    "mean_saccade_amplitude",
    "blink_count",
    "blink_rate",
    "pupil_mean",
    "pupil_std",
    "max_pupil_dilation",
    "pupil_slope"
]

 

# Check model paths.
if not Path(YOLO_MODEL_PATH).is_file():
    raise FileNotFoundError(
        f"YOLO model not found: {YOLO_MODEL_PATH}"
    )

if not Path(ATTENTION_MODEL_PATH).is_file():
    raise FileNotFoundError(
        f"Random Forest model not found: {ATTENTION_MODEL_PATH}"
    )


 # LOAD MODELS
 
print("Loading YOLO model...")

yolo_model = YOLO(YOLO_MODEL_PATH)

print("YOLO model loaded.")

print("Loading Random Forest model...")

attention_model = joblib.load(
    ATTENTION_MODEL_PATH
)

print("Random Forest model loaded.")


def get_classifier(model):
    """
    Return the final estimator if the loaded object is a Pipeline.
    Otherwise return the loaded estimator itself.
    """

    if hasattr(model, "named_steps"):

        if model.named_steps:
            return list(model.named_steps.values())[-1]

    return model


classifier = get_classifier(attention_model)

if hasattr(classifier, "classes_"):
    MODEL_CLASSES = list(classifier.classes_)
else:
    MODEL_CLASSES = None

if hasattr(attention_model, "n_features_in_"):

    if attention_model.n_features_in_ != len(FEATURE_COLUMNS):

        raise ValueError(
            "The loaded model expects "
            f"{attention_model.n_features_in_} features, "
            f"but this script supplies {len(FEATURE_COLUMNS)}."
        )

print("Model classes:", MODEL_CLASSES)
print("Feature count:", len(FEATURE_COLUMNS))


 # GENERAL HELPERS
 
def safe_float(value):
    """Convert a value to float, or return NaN."""

    try:

        if value is None:
            return np.nan

        result = float(value)

        if not np.isfinite(result):
            return np.nan

        return result

    except (TypeError, ValueError):
        return np.nan


def walk_dict(data):
    """
    Recursively yield dictionary keys and values.

    Used to find pupil and blink information without assuming
    one exact nesting structure in the gaze dictionary.
    """

    if isinstance(data, dict):

        for key, value in data.items():

            yield str(key).lower(), value

            yield from walk_dict(value)

    elif isinstance(data, (list, tuple)):

        for value in data:
            yield from walk_dict(value)


def extract_pupil_values(gaze):
    """
    Extract pupil diameter values from the gaze dictionary.

    Looks for keys containing 'pupil' and 'diameter'.

    Returns the available numeric pupil measurements.
    """

    values = []

    for key, value in walk_dict(gaze):

        if "pupil" in key and "diameter" in key:

            number = safe_float(value)

            if np.isfinite(number) and number > 0:
                values.append(number)

    return values


def extract_blink_indicator(gaze):
    """
    Look for an explicit blink indicator in the gaze dictionary.

    Returns:
        True  = explicit blink detected
        False = explicit non-blink value found
        None  = no explicit blink indicator available

    Missing gaze samples are NOT automatically counted as blinks.
    """

    for key, value in walk_dict(gaze):

        if "blink" in key:

            if isinstance(value, (bool, np.bool_)):
                return bool(value)

            if isinstance(value, (int, float)):
                return bool(value)

    return None


 # FEATURE EXTRACTION
 
def calculate_features(samples):
    """
    Calculate the 14 Random Forest features from a gaze window.

    Gaze coordinates are normalized Tobii gaze2d coordinates.

    IMPORTANT:
    These are transparent approximations. The exact calculations
    must match those used to train random_forest_model.joblib.
    """

    valid_samples = []

    for timestamp, gaze in samples:

        if timestamp is None or not isinstance(gaze, dict):
            continue

        point = gaze.get("gaze2d")

        if point is None or len(point) < 2:
            continue

        gx = safe_float(point[0])
        gy = safe_float(point[1])

        if not np.isfinite(gx) or not np.isfinite(gy):
            continue

        valid_samples.append(
            (float(timestamp), gx, gy, gaze)
        )

    if len(valid_samples) < 3:
        return None

    # Sort samples by timestamp.
    valid_samples.sort(key=lambda item: item[0])

    times = np.array(
        [item[0] for item in valid_samples],
        dtype=float
    )

    x = np.array(
        [item[1] for item in valid_samples],
        dtype=float
    )

    y = np.array(
        [item[2] for item in valid_samples],
        dtype=float
    )

    duration = max(
        float(times[-1] - times[0]),
        0.001
    )

    # --------------------------------------------------------
    # Gaze velocity and amplitude
    # --------------------------------------------------------

    dt = np.diff(times)

    dx = np.diff(x)
    dy = np.diff(y)

    valid_dt = dt > 0

    dt = dt[valid_dt]
    dx = dx[valid_dt]
    dy = dy[valid_dt]

    if len(dt) == 0:
        return None

    velocity = np.sqrt(
        dx ** 2 + dy ** 2
    ) / dt

    amplitude = np.sqrt(
        dx ** 2 + dy ** 2
    )

    # --------------------------------------------------------
    # Fixations
    # --------------------------------------------------------

    fixation_mask = (
        velocity <= SACCADE_VELOCITY_THRESHOLD
    )

    fixation_durations = []
    fixation_dispersions = []

    fixation_start = None

    for i, is_fixation in enumerate(fixation_mask):

        if is_fixation:

            if fixation_start is None:
                fixation_start = i

        else:

            if fixation_start is not None:

                end_index = i

                start_time = times[fixation_start]
                end_time = times[end_index]

                fixation_duration = (
                    end_time - start_time
                )

                if fixation_duration >= FIXATION_MIN_DURATION_S:

                    fixation_durations.append(
                        fixation_duration
                    )

                    points_x = x[
                        fixation_start:end_index + 1
                    ]

                    points_y = y[
                        fixation_start:end_index + 1
                    ]

                    dispersion = np.sqrt(
                        np.var(points_x)
                        +
                        np.var(points_y)
                    )

                    fixation_dispersions.append(
                        float(dispersion)
                    )

                fixation_start = None

    # Handle a fixation continuing to the end of the window.
    if fixation_start is not None:

        fixation_duration = (
            times[-1] - times[fixation_start]
        )

        if fixation_duration >= FIXATION_MIN_DURATION_S:

            fixation_durations.append(
                fixation_duration
            )

            points_x = x[fixation_start:]
            points_y = y[fixation_start:]

            fixation_dispersions.append(
                float(
                    np.sqrt(
                        np.var(points_x)
                        +
                        np.var(points_y)
                    )
                )
            )

    # --------------------------------------------------------
    # Saccades
    # --------------------------------------------------------

    saccade_mask = (
        velocity > SACCADE_VELOCITY_THRESHOLD
    )

    saccade_count = 0
    saccade_velocities = []
    saccade_amplitudes = []

    in_saccade = False
    current_velocities = []
    current_amplitudes = []

    for i, is_saccade in enumerate(saccade_mask):

        if is_saccade:

            if not in_saccade:
                current_velocities = []
                current_amplitudes = []

            in_saccade = True

            current_velocities.append(
                velocity[i]
            )

            current_amplitudes.append(
                amplitude[i]
            )

        else:

            if in_saccade:

                saccade_count += 1

                saccade_velocities.append(
                    float(np.mean(current_velocities))
                )

                saccade_amplitudes.append(
                    float(np.sum(current_amplitudes))
                )

                in_saccade = False

    if in_saccade:

        saccade_count += 1

        saccade_velocities.append(
            float(np.mean(current_velocities))
        )

        saccade_amplitudes.append(
            float(np.sum(current_amplitudes))
        )

    # --------------------------------------------------------
    # Blink features
    # --------------------------------------------------------

    blink_flags = [
        extract_blink_indicator(item[3])
        for item in valid_samples
    ]

    explicit_blink_data = [
        flag for flag in blink_flags
        if flag is not None
    ]

    if explicit_blink_data:

        blink_count = 0
        previous = False

        for flag in explicit_blink_data:

            if flag and not previous:
                blink_count += 1

            previous = flag

        blink_rate = blink_count / duration

    else:

        # No explicit blink information was supplied by the
        # gaze stream. Do not invent blink measurements.
        blink_count = np.nan
        blink_rate = np.nan

    # --------------------------------------------------------
    # Pupil features
    # --------------------------------------------------------

    pupil_records = []

    for timestamp, _, _, gaze in valid_samples:

        for pupil_value in extract_pupil_values(gaze):

            pupil_records.append(
                (timestamp, pupil_value)
            )

    if pupil_records:

        pupil_times = np.array(
            [item[0] for item in pupil_records],
            dtype=float
        )

        pupil_values = np.array(
            [item[1] for item in pupil_records],
            dtype=float
        )

        pupil_mean = float(
            np.mean(pupil_values)
        )

        pupil_std = float(
            np.std(pupil_values)
        )

        max_pupil_dilation = float(
            np.max(pupil_values)
        )

        if len(pupil_values) >= 2 and np.ptp(pupil_times) > 0:

            pupil_slope = float(
                np.polyfit(
                    pupil_times - pupil_times[0],
                    pupil_values,
                    1
                )[0]
            )

        else:

            pupil_slope = np.nan

    else:

        pupil_mean = np.nan
        pupil_std = np.nan
        max_pupil_dilation = np.nan
        pupil_slope = np.nan

    # --------------------------------------------------------
    # Build feature dictionary
    # --------------------------------------------------------

    features = {

        "fixation_count": len(fixation_durations),

        "mean_fixation_duration": (
            float(np.mean(fixation_durations))
            if fixation_durations
            else np.nan
        ),

        "mean_fixation_dispersion": (
            float(np.mean(fixation_dispersions))
            if fixation_dispersions
            else np.nan
        ),

        "saccade_count": saccade_count,

        "saccade_rate": (
            saccade_count / duration
        ),

        "mean_saccade_velocity": (
            float(np.mean(saccade_velocities))
            if saccade_velocities
            else np.nan
        ),

        "max_saccade_velocity": (
            float(np.max(saccade_velocities))
            if saccade_velocities
            else np.nan
        ),

        "mean_saccade_amplitude": (
            float(np.mean(saccade_amplitudes))
            if saccade_amplitudes
            else np.nan
        ),

        "blink_count": blink_count,

        "blink_rate": blink_rate,

        "pupil_mean": pupil_mean,

        "pupil_std": pupil_std,

        "max_pupil_dilation": max_pupil_dilation,

        "pupil_slope": pupil_slope
    }

    return features


 # RANDOM FOREST PREDICTION
 

def predict_attention(features):
    """
    Predict attention using the loaded Random Forest model.
    Uses the exact feature order from training.
    """

    # Build the input array using the 14 training features
    feature_values = [
        features.get(column, np.nan)
        for column in FEATURE_COLUMNS
    ]

    X = np.asarray(feature_values, dtype=np.float64).reshape(1, 14)

    # Debug output
    print("\n--- FEATURE DEBUG ---")
    for column in FEATURE_COLUMNS:
        print(column, "=", features.get(column, "MISSING"))

    print("Feature array shape:", X.shape)
    print("Feature array:", X)
    print("Missing values:", np.isnan(X).sum())
    print("---------------------")

    # Do not predict if features are missing
    if np.isinf(X).any():
        print("Invalid infinite feature values. Skipping prediction.")
        return {
            "state": "Insufficient data",
            "probs": None,
            "classes": MODEL_CLASSES,
            "features": features,
            "timestamp": time.time()
        }

    # NaN values are passed to the trained imputer
    prediction = attention_model.predict(X)[0]

    probabilities = None
    if hasattr(attention_model, "predict_proba"):
        probabilities = attention_model.predict_proba(X)[0]
        
    try:
        # Random Forest prediction
        prediction = attention_model.predict(X)[0]

        probabilities = None

        if hasattr(attention_model, "predict_proba"):
            probabilities = attention_model.predict_proba(X)[0]

        print("Attention prediction:", prediction)

        return {
            "state": prediction,
            "probs": probabilities,
            "classes": MODEL_CLASSES,
            "features": features,
            "timestamp": time.time()
        }

    except Exception as e:
        print("Random Forest prediction error:", e)

        return {
            "state": "Prediction error",
            "probs": None,
            "classes": MODEL_CLASSES,
            "features": features,
            "timestamp": time.time()
        }


 # YOLO / GAZE OBJECT MATCHING
 
def aoi_hit(detections, gx, gy):
    """
    Find the smallest YOLO bounding box containing the gaze point.
    """

    best = None
    best_area = np.inf

    for x1, y1, x2, y2, name in detections["boxes"]:

        inside = (
            x1 - GAZE_PADDING <= gx <= x2 + GAZE_PADDING
            and
            y1 - GAZE_PADDING <= gy <= y2 + GAZE_PADDING
        )

        if inside:

            area = (
                (x2 - x1)
                *
                (y2 - y1)
            )

            if area < best_area:

                best = name
                best_area = area

    return best


 # GAZE READER
 
async def gaze_reader(
    gaze_stream,
    gaze_data,
    sample_buffer
):
    """
    Read gaze samples continuously.

    Retains a rolling buffer for feature extraction.
    """

    while True:

        batch = [
            await gaze_stream.get()
        ]

        while True:

            try:
                batch.append(
                    gaze_stream.get_nowait()
                )

            except asyncio.QueueEmpty:
                break

        now = time.monotonic()

        for gaze, timestamp in batch:

            gaze = gaze or {}

            if timestamp is not None:

                sample_buffer.append(
                    (float(timestamp), gaze)
                )

        latest_gaze, latest_timestamp = batch[-1]

        if (
            latest_gaze
            and latest_gaze.get("gaze2d") is not None
        ):

            gaze_data.update(
                gaze=latest_gaze,
                timestamp=latest_timestamp,
                received_at=now
            )

        else:

            gaze_data["gaze"] = None

        gaze_data["count"] += len(batch)


 # DWELL TRACKER
 
class DwellTracker:

    def __init__(self):

        self.current = None
        self.since = None
        self.last_t = None
        self.total = {}

    def update(self, target, timestamp):

        if (
            self.last_t is not None
            and self.current is not None
        ):

            elapsed = max(
                0.0,
                timestamp - self.last_t
            )

            self.total[self.current] = (
                self.total.get(self.current, 0.0)
                +
                elapsed
            )

        if target != self.current:

            self.current = target
            self.since = timestamp

        self.last_t = timestamp

    def current_dwell(self, timestamp):

        if self.current is None or self.since is None:
            return 0.0

        return max(
            0.0,
            timestamp - self.since
        )


 # ATTENTION DISPLAY
 
def state_color(state):

    text = str(state).lower()

    if "attentive" in text:
        return (0, 200, 0)

    if "distracted" in text:
        return (0, 0, 255)

    if "losing" in text:
        return (0, 165, 255)

    return (255, 255, 255)


def draw_attention(img, attention):

    h, w = img.shape[:2]

    x = max(
        10,
        w - 370
    )

    y = 25

    cv2.putText(
        img,
        "RANDOM FOREST PREDICTION",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )

    y += 38

    if attention is None:

        cv2.putText(
            img,
            "Waiting for prediction...",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        return

    state = attention["state"]

    cv2.putText(
        img,
        f"State: {state}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        state_color(state),
        2
    )

    y += 35

    probabilities = attention.get("probs")
    classes = attention.get("classes")

    if probabilities is None or classes is None:
        return

    bar_width = min(
        250,
        w - x - 30
    )

    for label, probability in zip(
        classes,
        probabilities
    ):

        probability = float(
            np.clip(probability, 0.0, 1.0)
        )

        cv2.putText(
            img,
            f"{label}: {probability:.1%}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1
        )

        y += 8

        cv2.rectangle(
            img,
            (x, y),
            (x + bar_width, y + 12),
            (60, 60, 60),
            -1
        )

        cv2.rectangle(
            img,
            (x, y),
            (
                x + int(bar_width * probability),
                y + 12
            ),
            state_color(label),
            -1
        )

        y += 30


 # MAIN APPLICATION
 
async def main():

    print("Starting Tobii + YOLO + Random Forest application...")

    # Rolling gaze sample buffer.
    sample_buffer = deque()

    # Shared gaze information.
    gaze_data = {
        "gaze": None,
        "timestamp": None,
        "received_at": None,
        "count": 0
    }

    attention_result = None

    # CSV log.
    log_file = open(
        LOG_CSV,
        "w",
        newline="",
        encoding="utf-8"
    )

    log = csv.writer(log_file)

    log.writerow(
        [
            "time",
            "predicted_state",
            *[
                f"p_{label}"
                for label in (MODEL_CLASSES or [])
            ],
            *FEATURE_COLUMNS,
            "looking_at",
            "dwell_s"
        ]
    )

    dwell = DwellTracker()

    last_prediction_time = 0.0
    last_logged_prediction = None

    try:

        # ----------------------------------------------------
        # Connect to Tobii Glasses 3
        # ----------------------------------------------------

        async with connect_to_glasses.with_hostname(
            HOSTNAME
        ) as g3:

            print(
                f"Connected to Tobii Glasses 3: {HOSTNAME}"
            )

            async with g3.stream_rtsp(
                scene_camera=True,
                gaze=True
            ) as streams:

                async with streams.scene_camera.decode() as video_stream, \
                           streams.gaze.decode() as gaze_stream:

                    print("Streaming started.")
                    print("Press Q or ESC to quit.")

                    frame_queue = asyncio.Queue(
                        maxsize=1
                    )

                    detections = {
                        "boxes": [],
                        "t": None
                    }

                    # ------------------------------------------------
                    # Camera reader
                    # ------------------------------------------------

                    async def camera_reader():

                        while True:

                            frame, timestamp = await video_stream.get()

                            image = frame.to_ndarray(
                                format="bgr24"
                            )

                            if frame_queue.full():

                                try:
                                    frame_queue.get_nowait()

                                except asyncio.QueueEmpty:
                                    pass

                            await frame_queue.put(
                                (image, timestamp)
                            )

                    camera_task = asyncio.create_task(
                        camera_reader()
                    )

                    gaze_task = asyncio.create_task(
                        gaze_reader(
                            gaze_stream,
                            gaze_data,
                            sample_buffer
                        )
                    )

                    # ------------------------------------------------
                    # Display setup
                    # ------------------------------------------------

                    cv2.namedWindow(
                        WINDOW_NAME,
                        cv2.WINDOW_NORMAL
                    )

                    cv2.resizeWindow(
                        WINDOW_NAME,
                        WINDOW_WIDTH,
                        WINDOW_HEIGHT
                    )

                    fps = 0.0
                    frame_counter = 0
                    fps_start = time.monotonic()

                    gaze_hz = 0.0
                    previous_gaze_count = 0

                    try:

                        while True:

                            # Detect background task failures.
                            for name, task in [
                                ("camera", camera_task),
                                ("gaze", gaze_task)
                            ]:

                                if (
                                    task.done()
                                    and not task.cancelled()
                                    and task.exception()
                                ):

                                    print(
                                        f"{name} task crashed:"
                                    )

                                    raise task.exception()

                            # ----------------------------------------
                            # Get camera frame
                            # ----------------------------------------

                            image, frame_timestamp = (
                                await frame_queue.get()
                            )

                            # ----------------------------------------
                            # YOLO inference
                            # ----------------------------------------

                            results = await asyncio.to_thread(
                                lambda: yolo_model.predict(
                                    source=image,
                                    imgsz=IMAGE_SIZE,
                                    conf=CONFIDENCE,
                                    device=DEVICE,
                                    verbose=False
                                )[0]
                            )

                            annotated = results.plot()

                            height, width = annotated.shape[:2]

                            now = time.monotonic()

                            # ----------------------------------------
                            # Update detections
                            # ----------------------------------------

                            boxes = []

                            if (
                                results.boxes is not None
                                and len(results.boxes)
                            ):

                                box_values = (
                                    results.boxes.xyxy
                                    .cpu()
                                    .numpy()
                                )

                                class_values = (
                                    results.boxes.cls
                                    .cpu()
                                    .numpy()
                                    .astype(int)
                                )

                                for box, class_id in zip(
                                    box_values,
                                    class_values
                                ):

                                    x1, y1, x2, y2 = box

                                    name = results.names[class_id]

                                    if (
                                        AOI_CLASSES is None
                                        or name in AOI_CLASSES
                                    ):

                                        boxes.append(
                                            (
                                                x1 / width,
                                                y1 / height,
                                                x2 / width,
                                                y2 / height,
                                                name
                                            )
                                        )

                            detections["boxes"] = boxes
                            detections["t"] = now

                            # ----------------------------------------
                            # Gaze position and object
                            # ----------------------------------------

                            target = None

                            gaze = gaze_data["gaze"]

                            fresh = (
                                gaze_data["received_at"] is not None
                                and
                                now - gaze_data["received_at"]
                                <= GAZE_MAX_AGE_S
                            )

                            if (
                                gaze
                                and fresh
                                and gaze.get("gaze2d") is not None
                            ):

                                gx, gy = gaze["gaze2d"]

                                if (
                                    0 <= gx <= 1
                                    and 0 <= gy <= 1
                                ):

                                    target = aoi_hit(
                                        detections,
                                        gx,
                                        gy
                                    )

                                    color = (
                                        (0, 255, 0)
                                        if target
                                        else (0, 0, 255)
                                    )

                                    cv2.circle(
                                        annotated,
                                        (
                                            int(gx * width),
                                            int(gy * height)
                                        ),
                                        14,
                                        color,
                                        -1
                                    )

                                    cv2.circle(
                                        annotated,
                                        (
                                            int(gx * width),
                                            int(gy * height)
                                        ),
                                        18,
                                        (255, 255, 255),
                                        2
                                    )

                            # ----------------------------------------
                            # Dwell time
                            # ----------------------------------------

                            dwell.update(
                                target,
                                now
                            )

                            if target:

                                looking_text = (
                                    f"Looking at: {target} "
                                    f"({dwell.current_dwell(now):.1f}s)"
                                )

                            else:

                                looking_text = "Looking at: -"

                            cv2.putText(
                                annotated,
                                looking_text,
                                (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2
                            )

                            # ----------------------------------------
                            # Keep only recent gaze samples
                            # ----------------------------------------

                            while (
                                sample_buffer
                                and
                                sample_buffer[0][0]
                                < time.monotonic() - FEATURE_WINDOW_S
                            ):

                                sample_buffer.popleft()

                            # ----------------------------------------
                            # Random Forest prediction
                            # ----------------------------------------

                            if (
                                now - last_prediction_time
                                >= PREDICTION_INTERVAL_S
                            ):

                                last_prediction_time = now

                                samples = list(
                                    sample_buffer
                                )

                                if samples:

                                    features = calculate_features(
                                        samples
                                    )

                                    if features is not None:

                                        try:

                                            attention_result = (
                                                predict_attention(
                                                    features
                                                )
                                            )

                                        except Exception as error:

                                            print(
                                                "\nRandom Forest prediction error:",
                                                error
                                            )

                                            print(
                                                "Check missing-value handling "
                                                "and training feature preprocessing."
                                            )

                            # ----------------------------------------
                            # Draw ML prediction
                            # ----------------------------------------

                            draw_attention(
                                annotated,
                                attention_result
                            )

                            # ----------------------------------------
                            # CSV logging
                            # ----------------------------------------

                            if (
                                attention_result is not None
                                and
                                attention_result["timestamp"]
                                != last_logged_prediction
                            ):

                                last_logged_prediction = (
                                    attention_result["timestamp"]
                                )

                                probabilities = (
                                    attention_result.get("probs")
                                )

                                if probabilities is not None:

                                    probability_values = [
                                        float(value)
                                        for value in probabilities
                                    ]

                                else:

                                    probability_values = (
                                        [""] * len(MODEL_CLASSES or [])
                                    )

                                feature_values = [
                                    attention_result["features"][column]
                                    for column in FEATURE_COLUMNS
                                ]

                                log.writerow(
                                    [
                                        time.strftime(
                                            "%Y-%m-%d %H:%M:%S"
                                        ),
                                        attention_result["state"],
                                        *probability_values,
                                        *feature_values,
                                        target or "",
                                        dwell.current_dwell(now)
                                    ]
                                )

                                log_file.flush()

                            # ----------------------------------------
                            # FPS
                            # ----------------------------------------

                            frame_counter += 1

                            elapsed = now - fps_start

                            if elapsed >= 1.0:

                                gaze_hz = (
                                    gaze_data["count"]
                                    - previous_gaze_count
                                ) / elapsed

                                previous_gaze_count = (
                                    gaze_data["count"]
                                )

                                fps = frame_counter / elapsed

                                frame_counter = 0
                                fps_start = now

                            cv2.putText(
                                annotated,
                                f"YOLO FPS: {fps:.1f}",
                                (20, 80),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (255, 255, 0),
                                2
                            )

                            cv2.putText(
                                annotated,
                                f"Gaze: {gaze_hz:.1f} Hz",
                                (20, 115),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 0),
                                2
                            )

                            # ----------------------------------------
                            # Total dwell time
                            # ----------------------------------------

                            totals = "  ".join(
                                f"{name}: {seconds:.0f}s"
                                for name, seconds
                                in sorted(dwell.total.items())
                            )

                            cv2.putText(
                                annotated,
                                f"Dwell: {totals}",
                                (20, height - 20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 255),
                                2
                            )

                            # ----------------------------------------
                            # Show video
                            # ----------------------------------------

                            cv2.imshow(
                                WINDOW_NAME,
                                annotated
                            )

                            key = cv2.waitKey(1) & 0xFF

                            if key in (
                                ord("q"),
                                27
                            ):
                                break

                    finally:

                        camera_task.cancel()
                        gaze_task.cancel()

                        await asyncio.gather(
                            camera_task,
                            gaze_task,
                            return_exceptions=True
                        )

                        cv2.destroyAllWindows()

    finally:

        log_file.close()

        print("\nApplication stopped.")

        print("Dwell time per object:")

        for name, seconds in sorted(
            dwell.total.items(),
            key=lambda item: -item[1]
        ):

            print(
                f"{name:20s} {seconds:6.1f} seconds"
            )

        print(
            f"\nAttention log saved to: {Path(LOG_CSV).resolve()}"
        )


 # RUN
 
if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("Application interrupted.")

    except Exception:

        traceback.print_exc()
