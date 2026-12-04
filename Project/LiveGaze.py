"""
glasses_yolo_attention.py — Tobii Glasses 3 live view + YOLO + gaze + attention states.

What it does
  * shows your YOLO detections, the gaze dot and which object the gaze is on (dwell time)
  * checks EVERY gaze sample (50 Hz) against the latest YOLO boxes -> "on AOI" yes/no
  * estimates head movement from the scene camera (g3pylib cannot stream the IMU)
  * shows the attention state from your AOI rule (>=70 % attentive, 30-70 % losing, <30 % distracted)
    and, if a trained model is set, the model's state + probabilities
  * RECORDS gaze + AOI hits + head speed to  recordings/<participant>_<time>.jsonl
    -> these files are the training data for  attention_ml.py train   (labels come from the AOI rule)

Put it in the same folder as attention_model.py and attention_ml.py.  Press Q to quit.
"""
import asyncio
import csv
import json
import time
import traceback
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from g3pylib import connect_to_glasses

from attention_ml import CLASSES, LABEL_HI, LABEL_LO, SCENE_FOV, LiveAttentionML, load_bundle

# ======================================================================================
# SETTINGS
# ======================================================================================
HOSTNAME = "192.168.0.150"
PARTICIPANT_ID = "P01"            # recordings are named <participant>_<time>.jsonl (used for the splits!)

YOLO_MODEL_PATH = "/home/development/Desktop/MED7/MED7/runs/detect/train/weights/best.pt"
IMAGE_SIZE = 1920
CONFIDENCE = 0.2
DEVICE = 0 if torch.cuda.is_available() else "cpu"

AOI_CLASSES = None                # None = every YOLO class is an AOI; or e.g. {"robot", "tv"}
GAZE_PADDING = 0.015              # near-miss tolerance (fraction of image); gaze accuracy is ~1-2 deg
GAZE_MAX_AGE_S = 0.30             # don't draw a gaze dot older than this
# YOLO at imgsz 1920 can take a while per frame. A gaze sample only counts as "YOLO known" if the
# newest detection is younger than this. If your YOLO FPS is below ~2, raise it (or lower IMAGE_SIZE);
# otherwise windows are dropped as "no YOLO data" and training data is wasted.
YOLO_MAX_AGE_S = 1.0

# "" = AOI rule only. After training with `attention_ml.py train` point this at the saved model.
# (Different file from the old KMeans attention_model.joblib, which this script cannot load.)
ATTENTION_MODEL_PATH = "/tmp/tmpzvnncgnu/attention_ml.joblib"         # e.g. "/home/development/Desktop/MED7/MED7/Project/attention_ml.joblib"
RECORD_DIR = "recordings"         # "" = don't record
LOG_CSV = "attention_log.csv"     # "" = no csv log

WINDOW_NAME = "Tobii Glasses 3 - YOLO + Attention"
WINDOW_WIDTH, WINDOW_HEIGHT = 1280, 720    # resizable video window
# ======================================================================================

if not Path(YOLO_MODEL_PATH).is_file():
    raise FileNotFoundError(f"YOLO model not found: {YOLO_MODEL_PATH}")
if ATTENTION_MODEL_PATH and not Path(ATTENTION_MODEL_PATH).is_file():
    raise FileNotFoundError(f"Attention model not found: {ATTENTION_MODEL_PATH}")

print("Loading YOLO model...")
model = YOLO(YOLO_MODEL_PATH)
print(f"Model loaded! Device: {DEVICE}")


# --------------------------------------------------------------------------------------
# Background tasks
# --------------------------------------------------------------------------------------
async def camera_reader(video_stream, frame_queue, head_buffer):
    """Gets every scene frame, estimates head movement, keeps only the newest frame for YOLO.

    Head speed (deg/s) = how far the whole image shifts between two frames (phase correlation
    on a 160x90 grey copy) x the camera's field of view / time between frames."""
    prev, prev_ts, window = None, None, cv2.createHanningWindow((160, 90), cv2.CV_32F)
    while True:
        frame, timestamp = await video_stream.get()
        image = frame.to_ndarray(format="bgr24")
        small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        if prev is not None and timestamp is not None and prev_ts is not None and timestamp > prev_ts:
            (dx, dy), response = cv2.phaseCorrelate(prev, small, window)
            if response > 0.02:                                # skip frames without usable texture
                speed = np.hypot(dx / 160 * SCENE_FOV[0], dy / 90 * SCENE_FOV[1]) / (timestamp - prev_ts)
                head_buffer.append((timestamp, float(min(speed, 400.0))))
        prev, prev_ts = small, timestamp

        if frame_queue.full():
            try:
                frame_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        await frame_queue.put((image, timestamp))


def aoi_hit(detections, gx, gy):
    """Class of the smallest AOI box under the gaze point (normalised coords), else None."""
    best, best_area = None, np.inf
    for x1, y1, x2, y2, name in detections["boxes"]:
        if x1 - GAZE_PADDING <= gx <= x2 + GAZE_PADDING and y1 - GAZE_PADDING <= gy <= y2 + GAZE_PADDING:
            area = (x2 - x1) * (y2 - y1)
            if area < best_area:
                best, best_area = name, area
    return best


async def gaze_reader(gaze_stream, gaze_data, sample_buffer, detections):
    """ONLY job: keep the gaze dot fresh and tag each sample with its AOI hit.
    Drains the queue every time so the dot always shows the NEWEST sample (a backlog = frozen dot)."""
    while True:
        batch = [await gaze_stream.get()]
        while True:
            try:
                batch.append(gaze_stream.get_nowait())
            except asyncio.QueueEmpty:
                break
        now = time.monotonic()
        yolo_ok = detections["t"] is not None and now - detections["t"] < YOLO_MAX_AGE_S
        for gaze, ts in batch:
            gaze = gaze or {}
            hit = None
            if yolo_ok and gaze.get("gaze2d") is not None:
                hit = aoi_hit(detections, *gaze["gaze2d"])
            sample_buffer.append((gaze, ts, hit, yolo_ok))
        gaze, ts = batch[-1]
        if gaze and gaze.get("gaze2d") is not None:
            gaze_data.update(gaze=gaze, timestamp=ts, received_at=now)
        else:
            gaze_data["gaze"] = None                       # eyes lost -> no stale dot
        gaze_data["count"] += len(batch)


async def attention_worker(sample_buffer, head_buffer, gaze_data, estimator, record_file):
    """Every 0.5 s: records the samples and runs the attention model in a worker thread,
    so the video and the dot are never blocked."""
    heads_t, heads_v = deque(maxlen=400), deque(maxlen=400)

    def process(samples, heads):
        for t, v in heads:
            heads_t.append(t); heads_v.append(v)
            if record_file:
                record_file.write(json.dumps({"type": "head", "timestamp": t, "speed": v}) + "\n")
        ht, hv = np.array(heads_t), np.array(heads_v)
        latest = None
        for gaze, ts, hit, yolo_ok in samples:
            if ts is None:         # g3pylib gives None until the first RTCP report
                continue
            if record_file:
                record_file.write(json.dumps({"type": "gaze", "timestamp": ts, "data": gaze,
                                              "aoi": hit, "yolo": yolo_ok}) + "\n")
            head = float(np.interp(ts, ht, hv)) if len(ht) else None
            r = estimator.push(gaze, ts, hit, yolo_ok, head)
            if r:
                latest = r
        return latest

    while True:
        await asyncio.sleep(0.5)
        samples, heads = [], []
        while sample_buffer:
            samples.append(sample_buffer.popleft())
        while head_buffer:
            heads.append(head_buffer.popleft())
        if samples or heads:
            result = await asyncio.to_thread(process, samples, heads)
            if result:
                gaze_data["attention"] = result


# --------------------------------------------------------------------------------------
# Dwell time + drawing
# --------------------------------------------------------------------------------------
class DwellTracker:
    def __init__(self):
        self.current, self.since, self.last_t, self.total = None, None, None, {}

    def update(self, target, t):
        if self.last_t is not None and self.current is not None:
            self.total[self.current] = self.total.get(self.current, 0.0) + (t - self.last_t)
        if target != self.current:
            self.current, self.since = target, t
        self.last_t = t

    def current_dwell(self, t):
        return 0.0 if self.current is None else t - self.since


STATE_COLOR = {"attentive": (0, 200, 0), "losing_attention": (0, 165, 255), "distracted": (0, 0, 255)}


def draw_attention(img, att, has_model):
    h, w = img.shape[:2]
    x, y, bw, bh = w - 360, 20, 340, 26
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (60, 60, 60), -1)
    if att and att.get("aoi_ratio") is not None and np.isfinite(att["aoi_ratio"]):
        r = att["aoi_ratio"]
        cv2.rectangle(img, (x, y), (x + int(bw * r), y + bh), STATE_COLOR[att["rule"]], -1)
        cv2.putText(img, f"On AOI {r:.0%}", (x + 6, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, f"Rule:  {att['rule']}", (x, y + bh + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    STATE_COLOR[att["rule"]], 2)
        if has_model and att.get("probs") is not None:
            p = att["probs"]
            cv2.putText(img, f"Model: {att['state']}", (x, y + bh + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        STATE_COLOR[att["state"]], 2)
            cv2.putText(img, f"p(dist/lose/att) {p[0]:.2f}/{p[1]:.2f}/{p[2]:.2f}", (x, y + bh + 74),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    else:
        cv2.putText(img, att["state"] if att else "Attention: waiting for 4 s of data", (x + 6, y + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for frac in (LABEL_LO, LABEL_HI):                      # thresholds 30 % / 70 %
        cv2.line(img, (x + int(bw * frac), y), (x + int(bw * frac), y + bh), (255, 255, 255), 1)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (255, 255, 255), 1)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
async def main():
    estimator = LiveAttentionML(load_bundle(ATTENTION_MODEL_PATH) if ATTENTION_MODEL_PATH else None)
    record_file, record_path = None, None
    if RECORD_DIR:
        Path(RECORD_DIR).mkdir(exist_ok=True)
        record_path = Path(RECORD_DIR) / f"{PARTICIPANT_ID}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        record_file = open(record_path, "w", encoding="utf-8")
    log_file = open(LOG_CSV, "w", newline="", encoding="utf-8") if LOG_CSV else None
    log = csv.writer(log_file) if log_file else None
    if log:
        log.writerow(["time", "aoi_ratio", "rule_state", "model_state", "p_distracted", "p_losing",
                      "p_attentive", "looking_at", "dwell_s"])
    dwell, last_logged_t = DwellTracker(), None

    async with connect_to_glasses.with_hostname(HOSTNAME) as g3:
        print("=" * 70 + f"\nConnected to Tobii Glasses 3: {HOSTNAME}\n" + "=" * 70)
        async with g3.stream_rtsp(scene_camera=True, gaze=True) as streams:
            async with streams.scene_camera.decode() as video_stream, \
                       streams.gaze.decode() as gaze_stream:
                print("Running. Press Q to quit.")
                if record_path:
                    print(f"Recording training data -> {record_path}")

                frame_queue = asyncio.Queue(maxsize=1)
                gaze_data = {"gaze": None, "timestamp": None, "attention": None,
                             "received_at": None, "count": 0}
                detections = {"boxes": [], "t": None}
                sample_buffer, head_buffer = deque(), deque()
                tasks = {
                    "camera": asyncio.create_task(camera_reader(video_stream, frame_queue, head_buffer)),
                    "gaze": asyncio.create_task(gaze_reader(gaze_stream, gaze_data, sample_buffer, detections)),
                    "attention": asyncio.create_task(
                        attention_worker(sample_buffer, head_buffer, gaze_data, estimator, record_file)),
                }
                fps, frame_counter, fps_start = 0.0, 0, time.monotonic()
                gaze_hz, gaze_count_prev = 0.0, 0
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)
                try:
                    while True:
                        for name, task in tasks.items():       # a crashed task must never fail silently
                            if task.done() and not task.cancelled() and task.exception():
                                print(f"\n!!! {name} task crashed:")
                                traceback.print_exception(task.exception())
                                raise task.exception()
                        image, timestamp = await frame_queue.get()
                        results = await asyncio.to_thread(
                            lambda: model.predict(source=image, imgsz=IMAGE_SIZE, conf=CONFIDENCE,
                                                  device=DEVICE, verbose=False)[0])
                        annotated = results.plot()
                        height, width = annotated.shape[:2]
                        now = time.monotonic()

                        # share the newest detections (normalised boxes) with the gaze reader
                        boxes = []
                        if results.boxes is not None and len(results.boxes):
                            for (x1, y1, x2, y2), c in zip(results.boxes.xyxy.cpu().numpy(),
                                                           results.boxes.cls.cpu().numpy().astype(int)):
                                nm = results.names[c]
                                if AOI_CLASSES is None or nm in AOI_CLASSES:
                                    boxes.append((x1 / width, y1 / height, x2 / width, y2 / height, nm))
                        detections["boxes"], detections["t"] = boxes, now

                        target, g = None, gaze_data["gaze"]
                        fresh = gaze_data["received_at"] is not None and now - gaze_data["received_at"] <= GAZE_MAX_AGE_S
                        if g and fresh and g.get("gaze2d") is not None:
                            gx, gy = g["gaze2d"]
                            if 0 <= gx <= 1 and 0 <= gy <= 1:
                                target = aoi_hit(detections, gx, gy)
                                cv2.circle(annotated, (int(gx * width), int(gy * height)), 15,
                                           (0, 255, 0) if target else (0, 0, 255), -1)
                        dwell.update(target, now)
                        cv2.putText(annotated, f"Looking at: {target} ({dwell.current_dwell(now):.1f} s)"
                                    if target else "Looking at: -", (20, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                        att = gaze_data["attention"]
                        draw_attention(annotated, att, bool(ATTENTION_MODEL_PATH))
                        if log and att and att["t"] != last_logged_t and att.get("aoi_ratio") is not None:
                            last_logged_t = att["t"]
                            p = att.get("probs")
                            p_cols = [f"{v:.3f}" for v in p] if p is not None else ["", "", ""]
                            log.writerow([f"{att['t']:.3f}", f"{att['aoi_ratio']:.3f}", att["rule"],
                                          att["state"] if p is not None else ""] + p_cols +
                                         [target or "", f"{dwell.current_dwell(now):.2f}"])

                        frame_counter += 1
                        if (elapsed := now - fps_start) >= 1.0:
                            gaze_hz = (gaze_data["count"] - gaze_count_prev) / elapsed
                            gaze_count_prev = gaze_data["count"]
                            fps, frame_counter, fps_start = frame_counter / elapsed, 0, now
                        cv2.putText(annotated, f"YOLO FPS: {fps:.1f}", (20, 80),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                        age = (f"{(now - gaze_data['received_at']) * 1000:.0f} ms"
                               if gaze_data["received_at"] else "never")
                        ok = gaze_hz > 20 and gaze_data["received_at"] and now - gaze_data["received_at"] < 0.5
                        cv2.putText(annotated, f"Gaze: {gaze_hz:.0f} Hz, last valid {age} ago", (20, 115),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0) if ok else (0, 0, 255), 2)
                        totals = "  ".join(f"{k}: {v:.0f}s" for k, v in sorted(dwell.total.items()))
                        cv2.putText(annotated, f"Dwell  {totals}", (20, height - 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                        cv2.imshow(WINDOW_NAME, annotated)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q") or key == 27:
                            break
                finally:
                    for task in tasks.values():
                        task.cancel()
                    await asyncio.gather(*tasks.values(), return_exceptions=True)
                    cv2.destroyAllWindows()
                    for f in (record_file, log_file):
                        if f:
                            f.close()
                    print("\nStopped. Total dwell time per object:")
                    for k, v in sorted(dwell.total.items(), key=lambda kv: -kv[1]):
                        print(f"  {k:15s} {v:6.1f} s")
                    if record_path:
                        print(f"Training data saved -> {record_path.resolve()}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Application interrupted.")