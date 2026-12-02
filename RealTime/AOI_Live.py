import argparse, csv, json, math, queue, socket, threading, time
from collections import deque
from pathlib import Path
import cv2
import numpy as np


def normalize_gaze_message(msg):
    """Return a stable dict from adapter-flat or native Glasses 3 gaze JSON."""
    data = msg.get("data", msg)
    ts = msg.get("timestamp", msg.get("ts"))
    gaze2d = data.get("gaze2d")
    if ts is None or gaze2d is None:
        return None
    left = data.get("eyeleft") or {}
    right = data.get("eyeright") or {}
    valid = msg.get("valid", data.get("valid", True))
    # Native format has no single top-level valid flag. Require at least one
    # usable eye direction or a valid 2D point; explicit adapter flag wins.
    if "valid" not in msg and "valid" not in data:
        valid = all(v is not None for v in gaze2d) and len(gaze2d) == 2
    gyro = msg.get("imu_gyro", data.get("imu_gyro", [None, None, None]))
    return {
        "timestamp": float(ts), "gaze2d": gaze2d, "valid": bool(valid),
        "imu_gyro": gyro,
        "left_direction": left.get("gazedirection"),
        "right_direction": right.get("gazedirection"),
        "left_pupil": left.get("pupildiameter"),
        "right_pupil": right.get("pupildiameter"),
    }


class GazeUDPReceiver(threading.Thread):
    def __init__(self, host="127.0.0.1", port=5005, max_queue=10000):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.settimeout(0.5)
        self.samples = queue.Queue(maxsize=max_queue)
        self.running = True
        self.bad_messages = 0

    def run(self):
        while self.running:
            try:
                raw, _ = self.sock.recvfrom(65535)
                parsed = normalize_gaze_message(json.loads(raw.decode("utf-8")))
                if parsed is None:
                    self.bad_messages += 1
                    continue
                try:
                    self.samples.put_nowait(parsed)
                except queue.Full:
                    # Drop oldest to preserve low latency; count is visible in log.
                    try: self.samples.get_nowait()
                    except queue.Empty: pass
                    self.samples.put_nowait(parsed)
            except socket.timeout:
                continue
            except OSError:
                break
            except Exception as exc:
                self.bad_messages += 1
                print("UDP parse error:", exc)

    def close(self):
        self.running = False
        try: self.sock.close()
        except OSError: pass


class ORBRegionTracker:
    """Track a selected scene-camera ROI using ORB + homography."""
    def __init__(self, frame, roi, name):
        self.name = name
        x, y, w, h = map(int, roi)
        if w < 10 or h < 10: raise ValueError(f"ROI too small: {name}")
        template = frame[y:y+h, x:x+w]
        if template.size == 0: raise ValueError(f"Invalid ROI: {name}")
        self.template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        self.orb = cv2.ORB_create(nfeatures=1200)
        self.kp_ref, self.des_ref = self.orb.detectAndCompute(self.template_gray, None)
        self.ref_corners = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]).reshape(-1,1,2)
        self.last_polygon = np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.confidence = 0.0
        self.center = np.mean(self.last_polygon, axis=0)
        self.previous_center = None
        self.center_velocity = (0.0, 0.0)

    def update(self, frame, dt):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or self.des_ref is None or len(self.kp_ref) < 8:
            self.confidence = 0.0; return None
        pairs = self.matcher.knnMatch(self.des_ref, des, k=2)
        good = [m for pair in pairs if len(pair) == 2 for m,n in [pair] if m.distance < 0.72*n.distance]
        if len(good) < 8:
            self.confidence = 0.0; return None
        src = np.float32([self.kp_ref[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            self.confidence = 0.0; return None
        poly = cv2.perspectiveTransform(self.ref_corners, H).reshape(-1,2)
        ratio = float(inliers.mean()) if inliers is not None else 0.0
        area = abs(cv2.contourArea(poly.astype(np.float32)))
        if area < 150 or area > frame.shape[0]*frame.shape[1]*0.85 or ratio < 0.25:
            self.confidence = 0.0; return None
        new_center = np.mean(poly, axis=0)
        if self.previous_center is not None and dt > 0:
            self.center_velocity = tuple((new_center-self.previous_center)/dt)
        self.previous_center = new_center.copy()
        self.center = new_center
        self.last_polygon = poly
        self.confidence = min(1.0, ratio*min(1.0, len(good)/30.0))
        return poly


def point_inside(point, polygon):
    return polygon is not None and cv2.pointPolygonTest(
        np.asarray(polygon, dtype=np.float32).reshape(-1,1,2),
        (float(point[0]), float(point[1])), False) >= 0


class EyeMovementClassifier:
    """Streaming I-VT-like event classifier using scene-camera angular proxy."""
    def __init__(self, h_fov=95.0, v_fov=63.0, fixation_threshold=30.0,
                 saccade_threshold=100.0, min_fixation_ms=100,
                 min_saccade_ms=10, pursuit_max_target_speed=35.0):
        self.h_fov, self.v_fov = h_fov, v_fov
        self.fix_thr, self.sac_thr = fixation_threshold, saccade_threshold
        self.min_fix = min_fixation_ms/1000.0
        self.min_sac = min_saccade_ms/1000.0
        self.prev = None
        self.vel_hist = deque(maxlen=5)
        self.current = "UNKNOWN"
        self.event_start = None
        self.event_samples = 0
        self.pursuit_max_target_speed = pursuit_max_target_speed

    def _velocity(self, a, b, dt):
        # Image-plane angular velocity vector in deg/s (approximate FOV mapping).
        return np.array([(b[0]-a[0])*self.h_fov/dt,
                         (b[1]-a[1])*self.v_fov/dt], dtype=float)

    def update(self, ts, gaze, valid, target_velocity_deg_s=None,
               gaze_in_target=False):
        if not valid or gaze is None:
            self.prev = None; self.vel_hist.clear()
            return "TRACKING_LOSS_OR_BLINK", None, None
        try: x,y = float(gaze[0]), float(gaze[1])
        except (TypeError, ValueError, IndexError): return "UNKNOWN", None, None
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1):
            self.prev = None; self.vel_hist.clear()
            return "TRACKING_LOSS_OR_BLINK", None, None
        vel = None
        if self.prev is not None:
            old_ts, old_xy = self.prev
            dt = ts-old_ts
            if dt > 0:
                vel = self._velocity(old_xy, (x,y), dt)
                self.vel_hist.append(vel)
        self.prev = (ts, (x,y))
        smooth_vec = np.median(np.stack(self.vel_hist), axis=0) if self.vel_hist else vel
        if smooth_vec is None: return "UNKNOWN", None, None
        smooth_vel = float(np.linalg.norm(smooth_vec))

        # Require directional agreement and similar speeds before calling this
        # a pursuit candidate. A scalar speed match alone is not sufficient.
        pursuit = False
        if target_velocity_deg_s is not None and gaze_in_target and self.fix_thr < smooth_vel < self.sac_thr:
            target_vec = np.asarray(target_velocity_deg_s, dtype=float)
            target_speed = float(np.linalg.norm(target_vec))
            if target_speed > 0 and 1.0 <= target_speed <= self.pursuit_max_target_speed:
                alignment = float(np.dot(smooth_vec, target_vec) /
                                  (max(np.linalg.norm(smooth_vec), 1e-9)*target_speed))
                speed_ratio = smooth_vel / target_speed
                pursuit = alignment >= 0.70 and 0.5 <= speed_ratio <= 2.0
        if pursuit: label = "SMOOTH_PURSUIT_CANDIDATE"
        elif smooth_vel >= self.sac_thr: label = "SACCADE"
        elif smooth_vel <= self.fix_thr: label = "FIXATION_CANDIDATE"
        else: label = "OTHER_SLOW_OR_AMBIGUOUS"

        # Minimum-duration confirmation; output candidate labels in real time,
        # with event duration finalized when the label changes.
        if label != self.current:
            self.current, self.event_start, self.event_samples = label, ts, 1
        else:
            self.event_samples += 1
        duration = max(0.0, ts-(self.event_start or ts))
        if label == "FIXATION_CANDIDATE" and duration >= self.min_fix:
            label = "FIXATION"
        elif label == "SACCADE" and duration < self.min_sac:
            label = "SACCADE_CANDIDATE"
        return label, smooth_vel, duration


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--g3-ip", required=True)
    ap.add_argument("--gaze-port", type=int, default=5005)
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--min-confidence", type=float, default=0.35)
    ap.add_argument("--fixation-threshold", type=float, default=30.0)
    ap.add_argument("--saccade-threshold", type=float, default=100.0)
    ap.add_argument("--min-fixation-ms", type=int, default=100)
    ap.add_argument("--moving-target", default="ROBOT_FACE",
                    help="AOI name used as moving pursuit target; use NONE to disable")
    ap.add_argument("--csv-prefix", default="tobii_live")
    args = ap.parse_args()

    rtsp = f"rtsp://{args.g3_ip}:8554/live/all"
    cap = cv2.VideoCapture(rtsp, cv2.CAP_FFMPEG)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open RTSP stream: {rtsp}")
    ok, first = cap.read()
    if not ok: raise RuntimeError("RTSP opened but no scene-camera frame arrived")

    print("Select AOIs in the first scene frame. Press ENTER after each selection.")
    print("Create at least SCREEN and ROBOT_FACE; add any other relevant targets.")
    trackers = {}
    while True:
        name = input("AOI name (e.g. SCREEN, ROBOT_FACE, OBJECT_1), or DONE: ").strip()
        if name.upper() == "DONE": break
        if not name: continue
        roi = cv2.selectROI(f"Select AOI: {name}", first, False, False)
        cv2.destroyWindow(f"Select AOI: {name}")
        if roi[2] <= 0 or roi[3] <= 0: print("Skipped empty ROI"); continue
        trackers[name.upper()] = ORBRegionTracker(first, roi, name.upper())
    if not trackers: raise RuntimeError("Select at least one AOI")

    moving_name = None if args.moving_target.upper() == "NONE" else args.moving_target.upper()
    if moving_name and moving_name not in trackers:
        print(f"WARNING: moving target {moving_name} not selected; pursuit candidate disabled")
        moving_name = None

    receiver = GazeUDPReceiver(args.udp_host, args.gaze_port); receiver.start()
    classifier = EyeMovementClassifier(fixation_threshold=args.fixation_threshold,
        saccade_threshold=args.saccade_threshold, min_fixation_ms=args.min_fixation_ms)
    prefix = Path(args.csv_prefix)
    sample_path = str(prefix)+"_samples.csv"
    event_path = str(prefix)+"_events.csv"
    sf = open(sample_path, "w", newline="", encoding="utf-8")
    ef = open(event_path, "w", newline="", encoding="utf-8")
    sw, ew = csv.writer(sf), csv.writer(ef)
    sw.writerow(["tobii_timestamp_s","gaze_x","gaze_y","valid","eye_movement",
        "angular_velocity_proxy_deg_s","event_duration_s","aoi","target_speed_proxy_deg_s",
        "left_pupil_mm","right_pupil_mm","gyro_x","gyro_y","gyro_z","udp_queue_size"])
    ew.writerow(["event_type","start_timestamp_s","end_timestamp_s","duration_s",
        "sample_count","aoi","mean_velocity_proxy_deg_s","note"])

    frame = first; last_frame_time = time.monotonic(); last_status = last_frame_time
    last_sample_ts = None; active_event = None; event_velocities=[]; event_count=0
    latest_label = "WAITING_FOR_GAZE"; latest_aoi = "UNKNOWN"; latest_velocity = None
    target_speed = None
    print(f"Listening for gaze samples at {args.udp_host}:{args.gaze_port}")
    print(f"Writing {sample_path} and {event_path}; press q to quit, r to reselect AOIs")
    try:
        while True:
            if frame is not first:
                ok, frame = cap.read()
                if not ok: print("Scene video disconnected"); break
            now = time.monotonic(); frame_dt=max(0.001, now-last_frame_time); last_frame_time=now
            polygons={}
            for name,tr in trackers.items(): polygons[name]=tr.update(frame, frame_dt)

            # Drain all queued gaze packets and classify each unique sample once.
            samples=[]
            while True:
                try: samples.append(receiver.samples.get_nowait())
                except queue.Empty: break
            for sample in samples:
                ts=sample["timestamp"]
                if last_sample_ts is not None and ts <= last_sample_ts: continue
                last_sample_ts=ts
                g=sample["gaze2d"]; valid=sample["valid"]
                h,w=frame.shape[:2]
                gaze_px=(float(g[0])*w,float(g[1])*h) if valid and g and len(g)==2 else None
                aoi="UNKNOWN"
                if gaze_px is not None:
                    for name,poly in polygons.items():
                        if trackers[name].confidence >= args.min_confidence and point_inside(gaze_px,poly):
                            aoi=name; break
                    if aoi == "UNKNOWN" and all(p is not None for p in polygons.values()): aoi="OTHER"

                # Estimate selected target speed from scene image displacement.
                target_speed=None; in_target=False
                if moving_name and polygons.get(moving_name) is not None:
                    tr=trackers[moving_name]
                    # Convert pixel/sec to approximate angular speed using scene FOV.
                    target_speed=(tr.center_velocity[0]*95.0/max(w,1),
                                  tr.center_velocity[1]*63.0/max(h,1))
                    in_target=(aoi==moving_name)
                label,velocity,duration=classifier.update(ts,g,valid,target_speed,in_target)
                latest_label,latest_aoi,latest_velocity=label,aoi,velocity
                gyro=sample.get("imu_gyro") or [None,None,None]
                gyro=(list(gyro)+[None,None,None])[:3]
                target_speed_mag=(float(np.linalg.norm(target_speed)) if target_speed is not None else None)
                sw.writerow([ts, g[0] if g else None, g[1] if g else None, valid,
                    label,velocity,duration,aoi,target_speed_mag,sample.get("left_pupil"),
                    sample.get("right_pupil"),*gyro,receiver.samples.qsize()])
                sf.flush()

                # Event table groups consecutive sample labels; event records are
                # sample-driven and therefore retain Tobii rather than PC time.
                base_label=label.replace("_CANDIDATE", "")
                if active_event is None:
                    active_event=[base_label,ts,ts,0,[] ,aoi]
                elif base_label != active_event[0] or aoi != active_event[5]:
                    old=active_event
                    ew.writerow([old[0],old[1],old[2],old[2]-old[1],old[3],old[5],
                        float(np.mean(old[4])) if old[4] else None,"AOI/event boundary"])
                    active_event=[base_label,ts,ts,0,[],aoi]
                active_event[2]=ts; active_event[3]+=1
                if velocity is not None: active_event[4].append(velocity)

            # Draw AOIs and current gaze marker (latest sample coordinates).
            for name,tr in trackers.items():
                poly=polygons.get(name)
                if poly is not None:
                    cv2.polylines(frame,[poly.astype(np.int32)],True,(0,220,100),2)
                    cv2.putText(frame,f"{name} {tr.confidence:.2f}",tuple(poly[0].astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,220,100),2)
            if samples:
                g=samples[-1]["gaze2d"]
                if samples[-1]["valid"] and g and len(g)==2:
                    cv2.circle(frame,(int(g[0]*frame.shape[1]),int(g[1]*frame.shape[0])),10,(0,0,255),2)
            overlay=[f"Movement: {latest_label}",f"AOI: {latest_aoi}",
                f"Velocity proxy: {latest_velocity:.1f} deg/s" if latest_velocity is not None else "Velocity: --",
                f"UDP queue: {receiver.samples.qsize()} | malformed: {receiver.bad_messages}",
                "Blink not confirmed: invalid gaze = tracking loss OR blink"]
            for i,line in enumerate(overlay):
                y=28+i*27
                cv2.putText(frame,line,(15,y),cv2.FONT_HERSHEY_SIMPLEX,0.62,(0,0,0),4,cv2.LINE_AA)
                cv2.putText(frame,line,(15,y),cv2.FONT_HERSHEY_SIMPLEX,0.62,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow("Tobii G3 Live Eye Movement + AOI",frame)
            key=cv2.waitKey(1)&0xFF
            if key==ord("q"): break
            if key==ord("r"):
                print("Reselecting AOIs is not supported mid-run in this version; restart to reselect.")
            frame=None
    finally:
        if active_event is not None:
            old=active_event
            ew.writerow([old[0],old[1],old[2],old[2]-old[1],old[3],old[5],
                float(np.mean(old[4])) if old[4] else None,"End of session"])
        receiver.close(); cap.release(); sf.close(); ef.close(); cv2.destroyAllWindows()
        print("Saved:",sample_path,"and",event_path)


if __name__ == "__main__":
    main()
