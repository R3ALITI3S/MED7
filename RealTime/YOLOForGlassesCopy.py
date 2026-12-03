import asyncio
import time
import torch
from pathlib import Path

from ultralytics import YOLO
import cv2
from g3pylib import connect_to_glasses
from EyeMovementDetector import EyeMovementDetector

from collections import deque # Used to make a list
import csv


# connect to the glasses

P = 1 # Participant Nr

HOSTNAME = "192.168.0.150" #new http://192.168.0.150/ # old 192.168.75.51

# YOLO configuration
IMAGE_SIZE = 1920
CONFIDENCE = 0.4

# Use GPU if available, otherwise CPU
DEVICE = 0 if torch.cuda.is_available() else "cpu"

print("Loading custom YOLO segmentation model...")
#model = YOLO(r"C:\Users\nield\Desktop\GitHub\MED7\runs\detect\train2\weights\best.pt")

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"YOLO model weights not found: {MODEL_PATH}")

model = YOLO(MODEL_PATH)


# Just prints
print("Model loaded successfully! ;)")
print(f"Model path: {MODEL_PATH}")
print(f"Device: {DEVICE}")


async def camera_reader(video_stream, frame_queue):
    while True:
        frame, timestamp = await video_stream.get()
        image = frame.to_ndarray(format="bgr24")

        # Keep only the newest frame to reduce latency :)
        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass

        await frame_queue.put((image, timestamp))

# the gaze reader, the red dot.
async def gaze_reader(gaze_stream, gaze_data):

    while True:

        gaze, gaze_timestamp = await gaze_stream.get()

        if gaze and gaze_timestamp is not None:
            gaze_data["gaze"] = gaze
            gaze_data["timestamp"] = gaze_timestamp


async def main():
    attention_history = deque()
    async with connect_to_glasses.with_hostname(HOSTNAME) as g3:
        print("=" * 70)
        print(f"Connected to Tobii Glasses 3: {HOSTNAME}")
        print("=" * 70)

        async with g3.stream_rtsp(
            scene_camera=True,
            gaze=True,
        ) as streams:

            async with streams.scene_camera.decode() as video_stream:

                async with streams.gaze.decode() as gaze_stream:

                    print("Starting real-time YOLO segmentation...")
                    print("Press Q to quit.")

                    # Shared data
                    frame_queue = asyncio.Queue(maxsize=1)

                    gaze_data = {
                        "gaze": None,
                        "timestamp": None
                    }

                    # Initialize eye movement detector
                    eye_detector = EyeMovementDetector()

                    CSV_DIR = BASE_DIR / "RealTimeData"
                    CSV_DIR.mkdir(parents=True, exist_ok=True)

                    # CSV logging
                    csv_filename = CSV_DIR / f"Live_Eye_tracking_data_P{P}.csv"

                    csv_file = open(csv_filename, mode="w", newline="", encoding="utf-8")

                    csv_writer = csv.writer(csv_file)

                    # CSV headers
                    csv_writer.writerow([
                        "Time_Seconds",
                        "YOLO_FPS",
                        "Gaze_X",
                        "Gaze_Y",
                        "Gaze_Pixel_X",
                        "Gaze_Pixel_Y",
                        "Eye_Movement",
                        "Velocity",
                        "Duration",
                        "Attention",
                        "YOLO_Detections"
                    ])

                    print(f"Saving data to: {csv_filename}")

                    # Make sure CSV headers are saved
                    csv_file.flush()

                    # Start independent capture tasks
                    camera_task = asyncio.create_task(
                        camera_reader(video_stream, frame_queue)
                    )

                    gaze_task = asyncio.create_task(
                        gaze_reader(gaze_stream, gaze_data)
                    )

                    # FPS calculation
                    fps = 0
                    frame_counter = 0
                    fps_start = time.monotonic()

                    try:

                        test_start_time = time.monotonic() # Normal timer

                        while True:

                            test_elapsed = time.monotonic() - test_start_time # Timed counter instead of date-based

                            # Get newest camera frame
                            image, timestamp = await frame_queue.get()

                            # Initialize CSV variables for each frame
                            gx = None
                            gy = None
                            px = None
                            py = None

                            movement = "UNKNOWN"
                            velocity = 0.0
                            duration = 0.0
                            attention_label = "none"

                            # YOLO prediction
                            results = await asyncio.to_thread(
                                lambda: model.predict(
                                    source=image,
                                    imgsz=IMAGE_SIZE,
                                    conf=CONFIDENCE,
                                    device=DEVICE,
                                    verbose=False
                                )[0]
                            )

                            # Extract YOLO detections
                            detections = []

                            if results.boxes is not None:

                                for box, cls_id, conf in zip(
                                        results.boxes.xyxy,
                                        results.boxes.cls,
                                        results.boxes.conf
                                ):
                                    class_name = model.names[int(cls_id)]

                                    detections.append(
                                        f"{class_name}:{float(conf):.3f}"
                                    )

                            detections_string = "; ".join(detections)

                            # Annotate image
                            annotated_image = results.plot()

                            height, width = annotated_image.shape[:2]

                            # ------------------------------------------------
                            # EYE MOVEMENT ANALYSIS
                            # ------------------------------------------------

                            current_gaze = gaze_data["gaze"]

                            if current_gaze is not None:

                                gaze2d = current_gaze.get("gaze2d")

                                if gaze2d is not None:

                                    gx, gy = gaze2d

                                    if 0 <= gx <= 1 and 0 <= gy <= 1:

                                        # Get gaze timestamp
                                        gaze_timestamp = gaze_data["timestamp"]

                                        # Convert timestamp to seconds
                                        if hasattr(gaze_timestamp, "total_seconds"):
                                            gaze_time = gaze_timestamp.total_seconds()
                                        else:
                                            gaze_time = float(gaze_timestamp)

                                        # Classify eye movement
                                        movement, velocity, duration = eye_detector.update(
                                            (gx, gy),
                                            gaze_time
                                        )

                                        # Convert normalized gaze coordinates to pixels
                                        px = int(gx * width)
                                        py = int(gy * height)

                                        # ------------------------------------------------
                                        # ATTENTION CLASSIFICATION
                                        # ------------------------------------------------

                                        boxes = results.boxes

                                        if boxes is not None and len(boxes) > 0:

                                            for box, cls_id in zip(boxes.xyxy, boxes.cls):

                                                bx1, by1, bx2, by2 = box.tolist()

                                                class_name = model.names[int(cls_id)]

                                                if bx1 <= px <= bx2 and by1 <= py <= by2:
                                                    attention_label = class_name
                                                    break

                                                    #Save AOI history
                                                    attention_history.append(
                                                        (gaze_time, attention_label)
                                                    )

                                                    #Saves for each 2 seconds
                                                    while (
                                                            len(attention_history) > 0
                                                            and gaze_time - attention_history[0][0] > 2.0
                                                    ):

                                                        #Calculate ratios
                                                        attention_history.popleft()

                                                        total = len(attention_history)

                                                        screen_ratio = 0
                                                        robot_ratio = 0
                                                        outside_ratio = 0

                                                        if total > 0:
                                                            screen_count = sum(
                                                                1 for _, label in attention_history
                                                                if label == "TV"
                                                            )

                                                            robot_count = sum(
                                                                1 for _, label in attention_history
                                                                if label == "Mirokai"
                                                            )

                                                            outside_count = sum(
                                                                1 for _, label in attention_history
                                                                if label == "none"
                                                            )

                                                            screen_ratio = screen_count / total
                                                            robot_ratio = robot_count / total
                                                            outside_ratio = outside_count / total


                                                            #Attention state
                                                            if outside_ratio > 0.50:

                                                                attention_state = "DISTRACTED"

                                                            elif outside_ratio > 0.25:

                                                                attention_state = "LOSING ATTENTION"

                                                            else:

                                                                attention_state = "ATTENTIVE"


                                        # ------------------------------------------------
                                        # DRAW GAZE POINT
                                        # ------------------------------------------------

                                        colors = {
                                            "FIXATION": (0, 255, 0),
                                            "SACCADE": (0, 0, 255),
                                            "UNCLASSIFIED": (0, 255, 255),
                                            "UNKNOWN": (255, 255, 255)
                                        }

                                        color = colors.get(movement, (255, 255, 255))

                                        cv2.circle(
                                            annotated_image,
                                            (px, py),
                                            15,
                                            color,
                                            -1
                                        )

                                        # ------------------------------------------------
                                        # DRAW EYE MOVEMENT INFORMATION
                                        # ------------------------------------------------

                                        cv2.putText(
                                            annotated_image,
                                            f"Movement: {movement}",
                                            (20, 40),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.8,
                                            color,
                                            2
                                        )

                                        cv2.putText(
                                            annotated_image,
                                            f"Gaze: ({gx:.3f}, {gy:.3f})",
                                            (20, 75),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.6,
                                            (255, 255, 255),
                                            2
                                        )

                                        cv2.putText(
                                            annotated_image,
                                            f"Attention: {attention_label}",
                                            (20, 110),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.6,
                                            (255, 255, 255),
                                            2
                                        )

                                        cv2.putText(
                                            annotated_image,
                                            f"State: {attention_state}",
                                            (20, 215),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.7,
                                            (0, 255, 255),
                                            2
                                        )

                                        cv2.putText(
                                            annotated_image,
                                            f"Velocity: {velocity:.3f} norm/s",
                                            (20, 145),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.6,
                                            (255, 255, 255),
                                            2
                                        )

                                        cv2.putText(
                                            annotated_image,
                                            f"Duration: {duration:.3f}s",
                                            (20, 180),
                                            cv2.FONT_HERSHEY_SIMPLEX,
                                            0.6,
                                            (255, 255, 255),
                                            2
                                        )

                            # ------------------------------------------------
                            # FPS calculation
                            # ------------------------------------------------

                            frame_counter += 1
                            elapsed = time.monotonic() - fps_start

                            if elapsed >= 1.0:
                                fps = frame_counter / elapsed
                                frame_counter = 0
                                fps_start = time.monotonic()

                            # ------------------------------------------------
                            # SAVE CSV DATA
                            # ------------------------------------------------

                            csv_writer.writerow([
                                f"{test_elapsed:.3f}",
                                f"{fps:.1f}",
                                gx,
                                gy,
                                px,
                                py,
                                movement,
                                f"{velocity:.2f}",
                                f"{duration:.2f}",
                                attention_label,
                                detections_string
                            ])

                            csv_file.flush()

                            # ------------------------------------------------
                            # DISPLAY VIDEO
                            # ------------------------------------------------

                            cv2.putText(
                                annotated_image,
                                f"YOLO FPS: {fps:.1f}",
                                (20, 215),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (255, 255, 0),
                                2
                            )

                            cv2.putText(
                                annotated_image,
                                f"Timestamp: {test_elapsed:.2f}",
                                (20, height - 20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 255),
                                2
                            )

                            cv2.imshow(
                                "Tobii Glasses 3 - YOLO Segmentation",
                                annotated_image
                            )

                            key = cv2.waitKey(1) & 0xFF

                            if key == ord("q"):
                                break

                    finally:

                        camera_task.cancel()
                        gaze_task.cancel()

                        await asyncio.gather(
                            camera_task,
                            gaze_task,
                            return_exceptions=True
                        )

                        csv_file.close()
                        cv2.destroyAllWindows()

                        print("Real-time segmentation stopped.")
                        print(f"CSV saved to: {csv_filename}")


# HIT THE PEDAL
if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("Application interrupted.")