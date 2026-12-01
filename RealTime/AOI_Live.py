"""
Tobii Pro Glasses 3 markerless AOI prototype.

Video input:
    rtsp://<G3_ADDRESS>:8554/live/all

Gaze input:
    UDP JSON lines on localhost:5005. Each line:
    {"timestamp": 123.456, "gaze2d": [0.52, 0.41], "valid": true,
     "imu_gyro": [0.1, -0.2, 0.3]}

IMPORTANT:
- OpenCV VideoCapture reads the RTSP video track; it does NOT decode Tobii's
  separate RTSP gaze/IMU RTP data channels.
- A separate, version-matched Tobii stream adapter must forward gaze samples
  to this UDP socket. The adapter must preserve Tobii timestamps.
- This prototype uses manual ROI selection once, then ORB feature matching
  + homography to follow the selected regions as the scene camera moves.
- It is a prototype, not a validated research-grade eye-movement classifier.
"""

import argparse
import csv
import json
import math
import queue
import socket
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


class GazeUDPReceiver(threading.Thread):
    def __init__(self, host="127.0.0.1", port=5005): #192.168.0.150
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.samples = queue.Queue(maxsize=2000)
        self.running = True

    def run(self):
        while self.running:
            try:
                raw, _ = self.sock.recvfrom(65535)
                item = json.loads(raw.decode("utf-8"))
                if "gaze2d" in item and "timestamp" in item:
                    try:
                        self.samples.put_nowait(item)
                    except queue.Full:
                        try:
                            self.samples.get_nowait()
                        except queue.Empty:
                            pass
                        self.samples.put_nowait(item)
            except Exception as exc:
                print("Gaze UDP receive error:", exc)

    def close(self):
        self.running = False
        self.sock.close()


class ORBRegionTracker:
    """Track an initial selected rectangular region using ORB + homography."""

    def __init__(self, frame, roi, name):
        self.name = name
        x, y, w, h = [int(v) for v in roi]
        self.template = frame[y:y+h, x:x+w].copy()
        self.template_gray = cv2.cvtColor(self.template, cv2.COLOR_BGR2GRAY)
        self.orb = cv2.ORB_create(nfeatures=1200)
        self.kp_ref, self.des_ref = self.orb.detectAndCompute(
            self.template_gray, None
        )
        self.ref_corners = np.float32(
            [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]
        ).reshape(-1, 1, 2)
        self.last_polygon = np.float32(
            [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.good_matches = 0
        self.confidence = 0.0
        self.lost_frames = 0

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or self.des_ref is None or len(self.kp_ref) < 8:
            self.confidence = 0.0
            self.lost_frames += 1
            return None

        pairs = self.matcher.knnMatch(self.des_ref, des, k=2)
        good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
        self.good_matches = len(good)

        if len(good) < 8:
            self.confidence = 0.0
            self.lost_frames += 1
            return None

        src = np.float32([self.kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

        if H is None:
            self.confidence = 0.0
            self.lost_frames += 1
            return None

        poly = cv2.perspectiveTransform(self.ref_corners, H).reshape(-1, 2)
        inlier_ratio = float(inliers.mean()) if inliers is not None else 0.0
        area = abs(cv2.contourArea(poly.astype(np.float32)))
        frame_area = frame.shape[0] * frame.shape[1]

        # Reject implausible or unstable homographies.
        if area < 150 or area > frame_area * 0.85 or inlier_ratio < 0.25:
            self.confidence = 0.0
            self.lost_frames += 1
            return None

        self.last_polygon = poly
        self.confidence = min(1.0, inlier_ratio * min(1.0, len(good) / 30.0))
        self.lost_frames = 0
        return poly


def inside(point, polygon):
    if polygon is None:
        return False
    return cv2.pointPolygonTest(
        np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2),
        (float(point[0]), float(point[1])),
        False
    ) >= 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--g3-ip", required=True, help="Glasses 3 recorder IP/hostname")
    parser.add_argument("--gaze-port", type=int, default=5005)
    parser.add_argument("--min-confidence", type=float, default=0.35)
    parser.add_argument("--csv", default="aoi_live_log.csv")
    args = parser.parse_args()

    rtsp = f"rtsp://{args.g3_ip}:8554/live/all"
    cap = cv2.VideoCapture(rtsp, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open {rtsp}. Check network, recorder IP, RTSP access, and VLC."
        )

    ok, first = cap.read()
    if not ok:
        raise RuntimeError("RTSP opened but no scene-camera frame arrived.")

    print("Select the FULL MONITOR area in the first frame, then press ENTER.")
    screen_roi = cv2.selectROI("Select SCREEN AOI", first, False, False)
    cv2.destroyWindow("Select SCREEN AOI")
    print("Select ONLY THE ROBOT FACE in the first frame, then press ENTER.")
    face_roi = cv2.selectROI("Select ROBOT FACE AOI", first, False, False)
    cv2.destroyWindow("Select ROBOT FACE AOI")

    if screen_roi[2] <= 0 or face_roi[2] <= 0:
        raise RuntimeError("Both AOI selections are required.")

    screen_tracker = ORBRegionTracker(first, screen_roi, "SCREEN")
    face_tracker = ORBRegionTracker(first, face_roi, "ROBOT_FACE")

    gaze_rx = GazeUDPReceiver(port=args.gaze_port)
    gaze_rx.start()
    latest_gaze = None
    last_gaze_arrival = 0.0
    history = deque(maxlen=1500)
    dwell = {"SCREEN": 0.0, "ROBOT_FACE": 0.0, "OTHER": 0.0, "UNKNOWN": 0.0}
    previous_label = "UNKNOWN"
    previous_time = time.monotonic()
    last_log = 0.0

    csv_file = open(args.csv, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow([
        "wall_time", "gaze_timestamp", "gaze_x", "gaze_y", "aoi",
        "screen_confidence", "face_confidence", "head_gyro_x",
        "head_gyro_y", "head_gyro_z"
    ])

    frame = first
    print(f"Waiting for gaze JSON on UDP 127.0.0.1:{args.gaze_port}")
    print("Keys: q=quit, r=reselect both AOIs")

    try:
        while True:
            if frame is not first:
                ok, frame = cap.read()
                if not ok:
                    print("Scene video ended or disconnected.")
                    break

            now = time.monotonic()
            dt = max(0.0, min(0.2, now - previous_time))
            previous_time = now

            while True:
                try:
                    latest_gaze = gaze_rx.samples.get_nowait()
                    last_gaze_arrival = now
                except queue.Empty:
                    break

            screen_poly = screen_tracker.update(frame)
            face_poly = face_tracker.update(frame)

            aoi_ready = (
                screen_tracker.confidence >= args.min_confidence
                and face_tracker.confidence >= args.min_confidence
            )

            label = "UNKNOWN"
            gaze_px = None
            gaze_ts = None
            gyro = [None, None, None]

            if latest_gaze is not None:
                gaze_ts = latest_gaze.get("timestamp")
                g = latest_gaze.get("gaze2d")
                valid = latest_gaze.get("valid", True)
                gyro = latest_gaze.get("imu_gyro", [None, None, None])

                if (
                    valid and isinstance(g, (list, tuple)) and len(g) == 2
                    and all(v is not None for v in g)
                    and 0.0 <= float(g[0]) <= 1.0
                    and 0.0 <= float(g[1]) <= 1.0
                    and now - last_gaze_arrival < 0.25
                    and aoi_ready
                ):
                    h, w = frame.shape[:2]
                    gaze_px = (float(g[0]) * w, float(g[1]) * h)

                    if inside(gaze_px, screen_poly):
                        label = "SCREEN"
                    elif inside(gaze_px, face_poly):
                        label = "ROBOT_FACE"
                    else:
                        label = "OTHER"

            dwell[label] += dt
            history.append((now, label))

            # Draw AOI outlines and gaze.
            if screen_poly is not None:
                cv2.polylines(frame, [screen_poly.astype(np.int32)], True,
                              (255, 180, 0), 2)
                cv2.putText(frame, f"SCREEN {screen_tracker.confidence:.2f}",
                            tuple(screen_poly[0].astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 180, 0), 2)
            if face_poly is not None:
                cv2.polylines(frame, [face_poly.astype(np.int32)], True,
                              (0, 220, 100), 2)
                cv2.putText(frame, f"ROBOT FACE {face_tracker.confidence:.2f}",
                            tuple(face_poly[0].astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 100), 2)
            if gaze_px is not None:
                cv2.circle(frame, tuple(map(int, gaze_px)), 12, (0, 0, 255), 2)
                cv2.circle(frame, tuple(map(int, gaze_px)), 3, (0, 0, 255), -1)

            # Rolling valid AOI allocation over ~30 seconds.
            cutoff = now - 30.0
            while history and history[0][0] < cutoff:
                history.popleft()
            counts = {}
            for _, item in history:
                counts[item] = counts.get(item, 0) + 1
            total = sum(counts.get(k, 0) for k in ("SCREEN", "ROBOT_FACE", "OTHER"))
            if total:
                screen_pct = 100 * counts.get("SCREEN", 0) / total
                face_pct = 100 * counts.get("ROBOT_FACE", 0) / total
                other_pct = 100 * counts.get("OTHER", 0) / total
            else:
                screen_pct = face_pct = other_pct = 0.0

            # IMU gyro is shown as a movement indicator only; not yet used to
            # infer eye-in-head velocity or classify fixation/saccade.
            gyro_mag = None
            if len(gyro) == 3 and all(isinstance(v, (int, float)) for v in gyro):
                gyro_mag = math.sqrt(sum(float(v) ** 2 for v in gyro))

            overlay = [
                f"AOI: {label}",
                f"30s allocation: Screen {screen_pct:.1f}% | Face {face_pct:.1f}% | Other {other_pct:.1f}%",
                f"Screen track: {screen_tracker.confidence:.2f} | Face track: {face_tracker.confidence:.2f}",
                f"Head gyro magnitude: {gyro_mag:.1f} deg/s" if gyro_mag is not None else "Head gyro: no feed",
                "Eye movement: NOT CLASSIFIED (head compensation not yet validated)"
            ]
            y = 28
            for line in overlay:
                cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.62, (20, 20, 20), 4, cv2.LINE_AA)
                cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.62, (255, 255, 255), 1, cv2.LINE_AA)
                y += 27

            cv2.imshow("Tobii G3 Live AOI Prototype", frame)

            if now - last_log >= 0.05:
                writer.writerow([
                    time.time(), gaze_ts,
                    latest_gaze.get("gaze2d", [None, None])[0] if latest_gaze else None,
                    latest_gaze.get("gaze2d", [None, None])[1] if latest_gaze else None,
                    label, screen_tracker.confidence, face_tracker.confidence,
                    *gyro
                ])
                csv_file.flush()
                last_log = now

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                print("Reselect SCREEN AOI")
                sr = cv2.selectROI("Reselect SCREEN", frame, False, False)
                cv2.destroyWindow("Reselect SCREEN")
                print("Reselect ROBOT FACE AOI")
                fr = cv2.selectROI("Reselect ROBOT FACE", frame, False, False)
                cv2.destroyWindow("Reselect ROBOT FACE")
                if sr[2] > 0 and fr[2] > 0:
                    screen_tracker = ORBRegionTracker(frame, sr, "SCREEN")
                    face_tracker = ORBRegionTracker(frame, fr, "ROBOT_FACE")

            frame = None

    finally:
        gaze_rx.close()
        cap.release()
        csv_file.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
