"""
attention_model.py — real-time attention estimation from Tobii Pro Glasses 3 gaze data.
 
Pipeline
--------
1. PARSE      gaze samples (JSON lines from a recording, or live RTSP packets via g3pylib)
2. EVENTS     classify every sample as fixation / saccade / lost with a velocity-threshold
              filter (I-VT; Salvucci & Goldberg 2000; Olsen 2012) using angular velocity
              of the 3D gaze direction (deg/s), which is head-mounted friendly.
3. FEATURES   sliding windows (default 10 s, step 1 s) -> fixation, saccade, pupil,
              blink/data-loss and vergence statistics (Bixler & D'Mello 2016;
              Faber et al. 2018; Huang et al. 2019; Marquart & de Winter 2015).
4. MODEL      Random-forest classifier (attentive vs. inattentive) trained on windows
              from labelled sessions; outputs P(attentive) per window.
5. LIVE       subscribe to the glasses' gaze stream, keep a rolling buffer, and print
              a smoothed attention score every second.
 
Usage — NO LABELS (start here)
-----
  python attention_model.py demo-unlabelled                       # synthetic test of the no-label path
  python attention_model.py live    --host tg03b-XXXX             # heuristic score, no training needed
  python attention_model.py record  --host tg03b-XXXX --seconds 600 --out P01_session.jsonl
  python attention_model.py explore --data P01_session.jsonl P02_session.jsonl   # discover gaze states
  python attention_model.py live    --host tg03b-XXXX --model attention_gmm.joblib
 
Usage — WITH LABELS (once you have them)
-----
  python attention_model.py demo                                  # synthetic end-to-end test
  python attention_model.py record  --host tg03b-XXXX --label attentive   --seconds 300 --out s1_att.jsonl
  python attention_model.py record  --host tg03b-XXXX --label inattentive --seconds 300 --out s1_inatt.jsonl
  python attention_model.py train   --data s1_att.jsonl s1_inatt.jsonl --model attention_rf.joblib
  python attention_model.py replay  --file attachment.txt --model attention_rf.joblib
  python attention_model.py live    --host tg03b-XXXX --model attention_rf.joblib
 
Requirements: numpy, pandas, scikit-learn, joblib  (+ g3pylib for record/live; Python 3.10)
"""
from __future__ import annotations
 
# ======================================================================================
# NOTES ON THE TEAM'S  train_attention.py  (KMeans version; kept for reference)
# ======================================================================================
# What it is: unsupervised KMeans (k=3) over 1 s windows of gaze behaviour. It needs no labels
#   and produces cluster IDs only; the names "Attention class 0/1/2" are placeholders.
# Inputs / outputs: Project/data/*.jsonl|.txt|no extension -> attention_model.joblib,
#   gaze_clusters.csv, plots/. Live use: LiveAttention(bundle).push(sample, ts) -> {"cluster", ...}.
# Features (14 used; the docstring says 17, but extract_features also returns 3 gaze3d means
#   that FEATURE_COLUMNS leaves out): gaze x/y mean, std, range; dispersion; gaze speed
#   mean/std/max; sample_count; pupil mean/std/range.
#
# How it differs from attention_ml.py (the current pipeline) and why it matters:
#  1. No validation. Labels do not exist, so only a silhouette score is reported. Cluster IDs can
#     change on every training run, so cluster "2" today is not cluster "2" tomorrow.
#  2. balance_cluster_sizes() forces the three clusters to be (nearly) EQUAL in size. Real
#     attention is unlikely to be split into thirds, and live prediction (model.predict) does not
#     enforce the balance, so training and live behaviour differ.
#  3. 1 s windows. The AOI definitions use 3-5 s; one second holds only a few fixations.
#  4. Blinks and looking away vanish: samples with gaze outside [0,1] or without gaze2d are
#     dropped, so "lost eyes" and "looking off-screen" (distraction signals) are never seen.
#  5. Gaze speed is in image units/s (gaze2d). On head-worn glasses this mixes eye movement with
#     head movement; this file uses the 3D gaze direction in deg/s instead.
#  6. Raw pupil size is not normalised per person, so clusters can separate PEOPLE or lighting
#     instead of attention.
#  7. No AOI / YOLO information, so "time on screen / Mirokai" cannot be used.
#  8. Small code note: ax.boxplot(labels=...) is deprecated in matplotlib >= 3.9 (use tick_labels).
#
# Compatibility between the files:
#  * Old recordings (gaze_session.jsonl, lines {"type":"gaze","timestamp","data"}) load fine in
#    THIS file (load_jsonl) and in train_attention.py.
#  * attention_ml.py needs the new fields "aoi" and "yolo" (written by glasses_yolo_attention.py).
#    Old recordings have none, so every window is dropped as "no YOLO data" there.
#  * The two live scripts import different modules and different .joblib formats
#    (KMeans bundle vs "type":"ml3"); they cannot load each other's model files.
# ======================================================================================
 
# ======================================================================================
# QUICK SETTINGS — used when you press "Run" with no command-line arguments (e.g. PyCharm)
# ======================================================================================
GLASSES_HOST = "tg03b-080204129241"          # e.g. "tg03b-080200045321" (serial number) or the glasses' IP.
                           # Empty -> runs the offline synthetic demo instead of live.
MODEL_PATH = "/tmp/tmpzvnncgnu/attention_ml.joblib"            # e.g. "attention_gmm.joblib". Empty -> no-training heuristic score.
# ======================================================================================
 
import argparse
import asyncio
import json
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
 
import numpy as np
import pandas as pd
 
# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class Config:
    sample_rate_hz: float = 50.0        # G3 streams gaze at 50 Hz (100 Hz model optional)
    velocity_threshold: float = 30.0    # deg/s  — Tobii I-VT default (Olsen 2012)
    min_fixation_s: float = 0.060       # 60 ms minimum fixation (Olsen 2012)
    smoothing_samples: int = 3          # moving-average window on direction vectors
    window_s: float = 10.0              # feature window (Bixler & D'Mello: 4–12 s windows)
    step_s: float = 1.0                 # how often a new prediction is produced
    min_valid_ratio: float = 0.5        # skip windows with >50 % data loss (can't judge)
    ema_alpha: float = 0.3              # smoothing for the displayed live score
    baseline_s: float = 60.0            # unsupervised modes: personal baseline period
    heuristic_low: float = 0.35         # heuristic index below this = clearly below baseline
 
 
CFG = Config()
 
# --------------------------------------------------------------------------------------
# 1. PARSING
# --------------------------------------------------------------------------------------
COLUMNS = ["t", "gx", "gy", "dx", "dy", "dz", "depth", "pupil_l", "pupil_r", "valid"]
 
 
def parse_sample(msg: dict, ts: float | None = None) -> dict:
    """Turn one G3 gaze message into a flat row.
 
    Accepts both formats:
      * recording/livedata file: {"type":"gaze","timestamp":..,"data":{...}}
      * live RTSP (g3pylib):     {...data...} with timestamp passed separately
    An empty data object ({}) means the tracker lost the eyes (blink / look-away).
    """
    if "data" in msg:
        ts = msg.get("timestamp", ts)
        d = msg["data"]
    else:
        d = msg
    row = dict.fromkeys(COLUMNS, np.nan)
    row["t"] = float(ts) if ts is not None else time.time()
    row["valid"] = False
    if not d or "gaze2d" not in d:
        return row
 
    row["gx"], row["gy"] = d["gaze2d"]
    g3 = d.get("gaze3d")
    if g3:
        # gaze3d = convergence point in mm (scene camera coords). Its distance is a
        # vergence-depth proxy (Huang et al. 2019: vergence relates to internal thought).
        row["depth"] = float(np.linalg.norm(g3))
    # Average both eyes' direction vectors (unit vectors in the glasses' frame).
    dirs = [d[e]["gazedirection"] for e in ("eyeleft", "eyeright")
            if e in d and "gazedirection" in d[e]]
    if dirs:
        v = np.mean(dirs, axis=0)
        v = v / np.linalg.norm(v)
        row["dx"], row["dy"], row["dz"] = v
    for e, k in (("eyeleft", "pupil_l"), ("eyeright", "pupil_r")):
        if e in d and "pupildiameter" in d[e]:
            row[k] = d[e]["pupildiameter"]
    row["valid"] = True
    return row
 
 
def load_jsonl(path: str | Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue                      # skips HTML / log lines
            msg = json.loads(line)
            if msg.get("type", "gaze") != "gaze":
                continue
            rows.append(parse_sample(msg))
    if not rows:
        raise ValueError(f"No gaze samples found in {path}")
    return pd.DataFrame(rows, columns=COLUMNS)
 
 
# --------------------------------------------------------------------------------------
# 2. EVENT DETECTION (I-VT)
# --------------------------------------------------------------------------------------
def detect_events(df: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Adds 'vel' (deg/s) and 'event' in {'fix','sac','lost'} to a copy of df."""
    df = df.sort_values("t").reset_index(drop=True).copy()
    v = df[["dx", "dy", "dz"]].to_numpy(float)
    if cfg.smoothing_samples > 1:     # light noise reduction before differentiating
        v = (pd.DataFrame(v).rolling(cfg.smoothing_samples, center=True, min_periods=1)
             .mean().to_numpy(copy=True))
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
    dt = np.diff(df["t"].to_numpy())
    dot = np.clip(np.sum(v[1:] * v[:-1], axis=1), -1, 1)
    ang = np.degrees(np.arccos(dot))               # angle between consecutive samples
    vel = np.concatenate([[np.nan], ang / np.where(dt > 0, dt, np.nan)])
    df["vel"] = vel
 
    event = np.where(~df["valid"].to_numpy(bool) | np.isnan(vel), "lost",
                     np.where(vel > cfg.velocity_threshold, "sac", "fix"))
    # Merge too-short fixation runs into 'sac' (they are noise, not real fixations)
    min_len = max(1, int(round(cfg.min_fixation_s * cfg.sample_rate_hz)))
    run_id = (pd.Series(event) != pd.Series(event).shift()).cumsum()
    run_len = run_id.map(run_id.value_counts())
    event = np.where((event == "fix") & (run_len.to_numpy() < min_len), "sac", event)
    df["event"] = event
    return df
 
 
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end indices (inclusive) of consecutive True runs."""
    if not mask.any():
        return []
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))
 
 
# --------------------------------------------------------------------------------------
# 3. FEATURES
# --------------------------------------------------------------------------------------
FEATURES = [
    "fix_count_per_s", "fix_dur_mean", "fix_dur_std", "fix_dur_max", "fix_time_ratio",
    "sac_count_per_s", "sac_amp_mean", "sac_vel_peak_mean", "fix_sac_ratio",
    "dispersion_x", "dispersion_y", "path_length",
    "pupil_mean_rel", "pupil_std_rel", "pupil_slope",
    "lost_ratio", "blink_count_per_s",
    "depth_mean_log", "depth_std_log",
]
 
 
def window_features(w: pd.DataFrame, pupil_baseline: float, cfg: Config = CFG) -> dict | None:
    """Features for one window of event-labelled samples. None if too much data loss."""
    dur = w["t"].iloc[-1] - w["t"].iloc[0]
    if dur <= 0 or len(w) < 5:
        return None
    valid = w["valid"].to_numpy(bool)
    if valid.mean() < cfg.min_valid_ratio:
        return None
    ev = w["event"].to_numpy()
    t = w["t"].to_numpy()
 
    fix_runs = _runs(ev == "fix")
    sac_runs = _runs(ev == "sac")
    lost_runs = _runs(ev == "lost")
    fix_d = np.array([t[e] - t[s] + 1 / cfg.sample_rate_hz for s, e in fix_runs]) if fix_runs else np.array([0.0])
 
    vel = w["vel"].to_numpy()
    dt = 1 / cfg.sample_rate_hz
    sac_amp = [np.nansum(vel[s:e + 1]) * dt for s, e in sac_runs]
    sac_pk = [np.nanmax(vel[s:e + 1]) for s, e in sac_runs]
 
    # Blinks: data-loss runs between 80–500 ms (shorter = dropout, longer = look-away)
    blink_n = sum(1 for s, e in lost_runs if 0.08 <= (e - s + 1) * dt <= 0.5)
 
    gv = w.loc[valid]
    pupil = gv[["pupil_l", "pupil_r"]].mean(axis=1).to_numpy()
    pupil = pupil[~np.isnan(pupil)]
    base = pupil_baseline if pupil_baseline and pupil_baseline > 0 else (np.mean(pupil) if len(pupil) else 1.0)
    if len(pupil) > 2:
        pt = gv["t"].to_numpy()[: len(pupil)]
        slope = np.polyfit(pt - pt[0], pupil / base, 1)[0]
    else:
        slope = 0.0
    depth = np.log(gv["depth"].dropna().clip(lower=50).to_numpy())  # log: depth noise is multiplicative
    step = np.hypot(np.diff(gv["gx"]), np.diff(gv["gy"]))
 
    return {
        "fix_count_per_s": len(fix_runs) / dur,
        "fix_dur_mean": float(np.mean(fix_d)),
        "fix_dur_std": float(np.std(fix_d)),
        "fix_dur_max": float(np.max(fix_d)),
        "fix_time_ratio": float(np.mean(ev == "fix")),
        "sac_count_per_s": len(sac_runs) / dur,
        "sac_amp_mean": float(np.mean(sac_amp)) if sac_amp else 0.0,
        "sac_vel_peak_mean": float(np.mean(sac_pk)) if sac_pk else 0.0,
        "fix_sac_ratio": float(np.mean(ev == "fix") / max(np.mean(ev == "sac"), 1e-3)),
        "dispersion_x": float(gv["gx"].std()),
        "dispersion_y": float(gv["gy"].std()),
        "path_length": float(np.nansum(step)) / dur,
        "pupil_mean_rel": float(np.mean(pupil) / base) if len(pupil) else 1.0,
        "pupil_std_rel": float(np.std(pupil) / base) if len(pupil) else 0.0,
        "pupil_slope": float(slope),
        "lost_ratio": float(1 - valid.mean()),
        "blink_count_per_s": blink_n / dur,
        "depth_mean_log": float(np.mean(depth)) if len(depth) else 0.0,
        "depth_std_log": float(np.std(depth)) if len(depth) else 0.0,
    }
 
 
def make_windows(df: pd.DataFrame, cfg: Config = CFG, pupil_baseline: float | None = None) -> pd.DataFrame:
    """Slide a window over a whole session and return one feature row per step."""
    ev = detect_events(df, cfg)
    if pupil_baseline is None:   # per-person baseline: first 30 s of the session
        first = ev[ev["t"] < ev["t"].iloc[0] + 30]
        pupil_baseline = float(first[["pupil_l", "pupil_r"]].mean(axis=1).median())
    rows, t0, t_end = [], ev["t"].iloc[0], ev["t"].iloc[-1]
    start = t0
    while start + cfg.window_s <= t_end + 1e-9:
        w = ev[(ev["t"] >= start) & (ev["t"] < start + cfg.window_s)]
        f = window_features(w, pupil_baseline, cfg)
        if f is not None:
            f["t_end"] = start + cfg.window_s
            rows.append(f)
        start += cfg.step_s
    return pd.DataFrame(rows)
 
 
# --------------------------------------------------------------------------------------
# 4. MODEL
# --------------------------------------------------------------------------------------
def train(sessions: list[tuple[pd.DataFrame, int, str]], model_path: str, cfg: Config = CFG):
    """sessions: list of (raw_df, label 1=attentive/0=inattentive, group_id e.g. participant).
 
    Uses GroupKFold so windows from the same participant never appear in both train and
    test (overlapping windows leak information otherwise -> inflated accuracy)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import classification_report, roc_auc_score
    import joblib
 
    X, y, g = [], [], []
    for df, label, group in sessions:
        W = make_windows(df, cfg)
        X.append(W[FEATURES]); y += [label] * len(W); g += [group] * len(W)
    X = pd.concat(X, ignore_index=True); y = np.array(y); g = np.array(g)
    print(f"{len(X)} windows | attentive={int(y.sum())} inattentive={int((1 - y).sum())} | groups={len(set(g))}")
 
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                 class_weight="balanced", random_state=0, n_jobs=-1)
    n_splits = min(5, len(set(g)))
    if n_splits >= 2:
        proba = cross_val_predict(clf, X, y, groups=g, cv=GroupKFold(n_splits),
                                  method="predict_proba")[:, 1]
        print(f"\nLeave-participant-out cross-validation ({n_splits} folds):")
        print(classification_report(y, proba > 0.5, target_names=["inattentive", "attentive"], digits=3))
        if len(set(y)) == 2:
            print(f"ROC-AUC: {roc_auc_score(y, proba):.3f}")
    else:
        print("Only one participant/group: skipping cross-validation (add more people!).")
 
    clf.fit(X, y)
    imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("\nTop features:\n" + imp.head(8).round(3).to_string())
    joblib.dump({"model": clf, "features": FEATURES, "config": cfg.__dict__}, model_path)
    print(f"\nSaved model -> {model_path}")
    return clf
 
 
def load_model(path: str):
    import joblib
    return joblib.load(path)
 
 
# --------------------------------------------------------------------------------------
# 4b. NO-LABEL (UNSUPERVISED) MODELS
# --------------------------------------------------------------------------------------
# Without labels we cannot *learn* what attention looks like, so we borrow the direction
# of each effect from published studies, and measure every feature relative to the
# person's own baseline (people differ a lot in pupil size, fixation style, etc.).
#   +  = more of this -> more attentive,  - = more of this -> less attentive
HEURISTIC_WEIGHTS = {
    "fix_dur_mean":      -1.0,  # longer fixations during mind wandering (Reichle et al. 2010; Bixler & D'Mello 2016)
    "fix_dur_max":       -0.5,  # "staring" episodes
    "sac_count_per_s":   +1.0,  # fewer saccades when mind wanders / zoning out
    "fix_sac_ratio":     -0.5,
    "path_length":       +0.5,  # less active exploration of the scene
    "pupil_std_rel":     -1.0,  # larger pupil variability during mind wandering (Bixler & D'Mello 2016)
    "pupil_mean_rel":    +0.5,  # task-evoked dilation with effort (Kahneman & Beatty 1966; Marquart & de Winter 2015)
    "blink_count_per_s": -0.75, # blink rate rises during mind wandering (Smilek, Carriere & Cheyne 2010)
    "lost_ratio":        -0.5,  # eyes closed / looking away
}
CLUSTER_FEATURES = list(HEURISTIC_WEIGHTS)
 
 
@dataclass
class PersonBaseline:
    """Robust per-person normalisation: z = (x - median) / (1.4826 * MAD)."""
    med: dict
    scale: dict
 
    @classmethod
    def fit(cls, feats: list[dict] | pd.DataFrame) -> "PersonBaseline":
        F = pd.DataFrame(feats)[FEATURES]
        med = F.median()
        mad = (F - med).abs().median() * 1.4826
        std = F.std().fillna(0)
        # MAD can be 0 for count features in short baselines -> fall back to std, then a floor
        scale = mad.where(mad > 1e-9, std).where(lambda s: s > 1e-9, 1e-3)
        return cls(med.to_dict(), scale.to_dict())
 
    def z(self, f: dict) -> dict:
        return {k: float(np.clip((f[k] - self.med[k]) / self.scale[k], -4, 4)) for k in FEATURES}
 
 
def heuristic_score(z: dict) -> float:
    """0..1 index; 0.5 = same as the person's baseline, >0.5 more attentive-looking."""
    s = sum(w * z[k] for k, w in HEURISTIC_WEIGHTS.items())
    s /= sum(abs(w) for w in HEURISTIC_WEIGHTS.values())
    return float(1 / (1 + np.exp(-2.0 * s)))
 
 
def gmm_score(bundle: dict, z: dict) -> float:
    X = np.array([[z[k] for k in bundle["features"]]])
    return float(bundle["model"].predict_proba(X)[0, bundle["attentive_component"]])
 
 
def explore(paths: list[str], model_path: str, cfg: Config = CFG, n_states: int = 2):
    """Unsupervised discovery: fit a Gaussian mixture on baseline-normalised window
    features from unlabelled sessions. The model finds natural 'gaze states'; we only
    *name* them afterwards, using the literature-based heuristic score of each cluster."""
    from sklearn.mixture import GaussianMixture
    import joblib
 
    Z, src = [], []
    for p in paths:
        W = make_windows(load_jsonl(p), cfg)
        if len(W) < 10:
            print(f"skip {p}: only {len(W)} windows"); continue
        base = PersonBaseline.fit(W[W["t_end"] <= W["t_end"].iloc[0] + cfg.baseline_s])
        for _, row in W.iterrows():
            Z.append(base.z(row)); src.append(Path(p).name)
    Z = pd.DataFrame(Z)
    X = Z[CLUSTER_FEATURES].to_numpy()
    gmm = GaussianMixture(n_states, covariance_type="diag", n_init=5, random_state=0).fit(X)
    comp = gmm.predict(X)
    Z["state"], Z["file"] = comp, src
    Z["heuristic"] = [heuristic_score(r) for r in Z.to_dict("records")]
    order = Z.groupby("state")["heuristic"].mean().sort_values()
    att = int(order.index[-1])
 
    print(f"\n{len(Z)} windows from {len(set(src))} files -> {n_states} states")
    prof = Z.groupby("state")[CLUSTER_FEATURES + ["heuristic"]].mean().T.round(2)
    prof.columns = [f"state {c}{' (=attentive?)' if c == att else ''}" for c in prof.columns]
    print("\nMean z-score per state (vs. personal baseline):\n" + prof.to_string())
    print("\nShare of time in each state per file:")
    print(pd.crosstab(Z["file"], Z["state"], normalize="index").round(2).to_string())
    joblib.dump({"type": "gmm", "model": gmm, "features": CLUSTER_FEATURES,
                 "attentive_component": att, "config": cfg.__dict__}, model_path)
    print(f"\nSaved unsupervised model -> {model_path}")
    print("NOTE: the 'attentive' name is an assumption from the literature, not verified.")
 
 
# --------------------------------------------------------------------------------------
# 5. REAL-TIME ESTIMATOR
# --------------------------------------------------------------------------------------
@dataclass
class LiveAttention:
    """Feed samples one at a time; every `step_s` it returns a new attention score.
    bundle = None -> unsupervised heuristic | {"type":"gmm"} -> clusters | RF bundle -> supervised."""
    bundle: dict | None = None
    cfg: Config = field(default_factory=Config)
    person: "PersonBaseline | None" = None
    _base_feats: list = field(default_factory=list)
    buf: deque = field(default_factory=deque)
    baseline: float | None = None
    _baseline_vals: list = field(default_factory=list)
    _t_first: float | None = None
    _last_pred_t: float = -np.inf
    score: float | None = None
 
    def push(self, msg: dict, ts: float | None = None) -> dict | None:
        row = parse_sample(msg, ts)
        t = row["t"]
        if self._t_first is None:
            self._t_first = t
        self.buf.append(row)
        while self.buf and self.buf[0]["t"] < t - self.cfg.window_s:
            self.buf.popleft()
        # Pupil baseline from the first 30 s (as in training)
        if self.baseline is None:
            if row["valid"] and not np.isnan(row["pupil_l"]):
                self._baseline_vals.append(np.nanmean([row["pupil_l"], row["pupil_r"]]))
            if t - self._t_first >= 30 and self._baseline_vals:
                self.baseline = float(np.median(self._baseline_vals))
        # Not enough history yet, or not time for the next prediction
        if t - self._t_first < self.cfg.window_s or t - self._last_pred_t < self.cfg.step_s:
            return None
        self._last_pred_t = t
        df = pd.DataFrame(list(self.buf), columns=COLUMNS)
        f = window_features(detect_events(df, self.cfg),
                            self.baseline or float(np.nanmedian(self._baseline_vals or [1.0])), self.cfg)
        if f is None:
            return {"t": t, "score": self.score, "state": "no-data (eyes not tracked)"}
        kind = (self.bundle or {}).get("type", "rf") if self.bundle else "heuristic"
        if kind == "rf":
            X = pd.DataFrame([f])[self.bundle["features"]]
            p = float(self.bundle["model"].predict_proba(X)[0, 1])
        else:
            # Unsupervised modes: everything is relative to this person's own baseline
            if self.person is None:
                self._base_feats.append(f)
                if t - self._t_first < self.cfg.baseline_s:
                    left = self.cfg.baseline_s - (t - self._t_first)
                    return {"t": t, "score": None, "state": f"calibrating baseline... {left:.0f} s left"}
                self.person = PersonBaseline.fit(self._base_feats)
            z = self.person.z(f)
            p = heuristic_score(z) if kind == "heuristic" else gmm_score(self.bundle, z)
        a = self.cfg.ema_alpha
        self.score = p if self.score is None else a * p + (1 - a) * self.score
        if kind == "heuristic":   # relative index: 0.5 = like the baseline minute
            state = ("LESS focused than baseline" if self.score < self.cfg.heuristic_low
                     else "as focused as baseline (or more)")
        else:
            state = "ATTENTIVE" if self.score >= 0.5 else "inattentive"
        return {"t": t, "raw": p, "score": self.score, "state": state}
 
 
def _print_pred(r: dict):
    if r["score"] is None:
        print(f"[{r['t']:9.2f}] {r['state']}")
        return
    bar = "#" * int(r["score"] * 20)
    print(f"[{r['t']:9.2f}] attention={r['score']:.2f} |{bar:<20}| {r['state']}")
 
 
async def run_live(host: str, model_path: str, record_to: str | None = None,
                   seconds: float | None = None, label: str | None = None):
    """Connect to the glasses and stream gaze. Prints predictions if a model is given,
    and/or records raw samples (JSON lines) for later training."""
    from g3pylib import connect_to_glasses   # pip install g3pylib (Python 3.10)
 
    est = LiveAttention(load_model(model_path) if model_path else None) if (model_path or not record_to) else None
    out = open(record_to, "w", encoding="utf-8") if record_to else None
    t_start = time.time()
    async with connect_to_glasses.with_hostname(host) as g3:
        async with g3.stream_rtsp(scene_camera=False, gaze=True) as streams:
            async with streams.gaze.decode() as gaze_queue:
                print("Streaming gaze... Ctrl+C to stop")
                while seconds is None or time.time() - t_start < seconds:
                    msg, ts = await gaze_queue.get()
                    ts = ts if ts is not None else time.time()
                    if out:
                        out.write(json.dumps({"type": "gaze", "timestamp": ts,
                                              "label": label, "data": msg}) + "\n")
                    if est:
                        r = est.push(msg, ts)
                        if r:
                            _print_pred(r)
    if out:
        out.close()
        print(f"Saved -> {record_to}")
 
 
def run_replay(path: str, model_path: str, realtime: bool = False):
    """Feed a recorded file through the live estimator, exactly as live data would."""
    est = LiveAttention(load_model(model_path) if model_path else None)
    n, prev = 0, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if realtime and prev is not None:
                time.sleep(max(0, msg["timestamp"] - prev))
            prev = msg.get("timestamp")
            n += 1
            r = est.push(msg)
            if r:
                _print_pred(r)
    if n and est.score is None:
        print(f"Read {n} samples ({n / CFG.sample_rate_hz:.1f} s) — need at least "
              f"{CFG.window_s:.0f} s of data before the first prediction.")
 
 
# --------------------------------------------------------------------------------------
# SYNTHETIC DATA (only for testing the pipeline — NOT real participants)
# --------------------------------------------------------------------------------------
def synth_session(attentive: bool, seconds: float = 120, seed: int = 0, person_pupil: float = 4.0):
    """Generates G3-format gaze messages with qualitatively literature-like differences:
    attentive -> regular fixations ~250 ms, frequent saccades, task-coupled pupil;
    inattentive -> longer, staring fixations, fewer saccades, more pupil variability,
    more blinks, closer vergence depth (Faber 2018; Huang 2019)."""
    rng = np.random.default_rng(seed)
    fs, n = CFG.sample_rate_hz, int(seconds * CFG.sample_rate_hz)
    msgs, t, i = [], 0.0, 0
    pos = np.array([0.5, 0.5])
    fix_mu = 0.25 if attentive else 0.45
    while i < n:
        fix_len = max(3, int(rng.gamma(4, fix_mu / 4) * fs))
        target = np.clip(pos + rng.normal(0, 0.12 if attentive else 0.05, 2), 0.05, 0.95)
        sac_len = rng.integers(2, 4)
        path = [pos + (target - pos) * k / sac_len for k in range(1, sac_len + 1)] + [target] * fix_len
        for p in path:
            if i >= n:
                break
            if rng.random() < (0.004 if attentive else 0.008):   # blink start
                for _ in range(rng.integers(5, 15)):
                    msgs.append({"type": "gaze", "timestamp": t, "data": {}}); t += 1 / fs; i += 1
            jitter = rng.normal(0, 0.002, 2)
            gx, gy = p + jitter
            ang_x, ang_y = (gx - 0.5) * np.radians(95), (gy - 0.5) * np.radians(63)
            d = np.array([np.sin(ang_x), -np.sin(ang_y), 1.0]); d /= np.linalg.norm(d)
            depth = rng.normal(900 if attentive else 600, 80)
            pupil = person_pupil * (1.05 if attentive else 1.0) + 0.15 * np.sin(t / (3 if attentive else 7)) \
                + rng.normal(0, 0.03 if attentive else 0.08)
            msgs.append({"type": "gaze", "timestamp": t, "data": {
                "gaze2d": [gx, gy], "gaze3d": list(d * depth),
                "eyeleft": {"gazedirection": list(d), "pupildiameter": pupil + 0.1},
                "eyeright": {"gazedirection": list(d), "pupildiameter": pupil - 0.1}}})
            t += 1 / fs; i += 1
        pos = target
    return msgs
 
 
def run_demo(model_path="attention_rf_synthetic.joblib"):
    print("=== DEMO on SYNTHETIC data (tests the code, says nothing about real accuracy) ===\n")
    sessions = []
    for person in range(6):
        pp = 3.5 + 0.3 * person
        for att in (True, False):
            msgs = synth_session(att, 120, seed=person * 10 + att, person_pupil=pp)
            df = pd.DataFrame([parse_sample(m) for m in msgs], columns=COLUMNS)
            sessions.append((df, int(att), f"P{person}"))
    train(sessions, model_path)
    print("\n--- simulated live stream: 30 s attentive then 30 s inattentive (new person) ---")
    est = LiveAttention(load_model(model_path))
    a = synth_session(True, 40, seed=999, person_pupil=4.2)
    b = synth_session(False, 30, seed=998, person_pupil=4.2)
    off = a[-1]["timestamp"] + 1 / CFG.sample_rate_hz
    for m in b:
        m["timestamp"] += off
    for m in a + b:
        r = est.push(m)
        if r and int(r["t"]) % 5 == 0:
            _print_pred(r)
 
 
def run_demo_unlabelled():
    """Unlabelled synthetic sessions where attention changes over time unknown to the model;
    we only use the hidden truth afterwards to check whether the no-label methods track it."""
    import tempfile, os
    print("=== NO-LABEL DEMO on SYNTHETIC data (tests the code, not real validity) ===")
    tmp = tempfile.mkdtemp(); paths, truth = [], {}
    for person in range(4):
        pp = 3.5 + 0.4 * person
        blocks = [True, False, True, False, True]          # hidden ground truth, 60 s each
        msgs, off, tl = [], 0.0, []
        for k, att in enumerate(blocks):
            b = synth_session(att, 60, seed=100 * person + k, person_pupil=pp)
            for m in b:
                m["timestamp"] += off
            off = b[-1]["timestamp"] + 1 / CFG.sample_rate_hz
            msgs += b; tl.append((off, att))
        path = os.path.join(tmp, f"P{person}_session.jsonl")
        with open(path, "w") as f:
            f.writelines(json.dumps(m) + "\n" for m in msgs)
        paths.append(path); truth[path] = tl
    model = os.path.join(tmp, "gmm.joblib")
    explore(paths, model)
 
    def true_state(tl, t):
        return next(att for end, att in tl if t <= end)
    for name, bundle in (("heuristic", None), ("gmm", load_model(model))):
        hits = n = 0
        for p in paths:
            est = LiveAttention(bundle)
            for line in open(p):
                r = est.push(json.loads(line))
                # score only windows lying fully inside one block, after calibration
                if r and r["score"] is not None and (r["t"] % 60) > CFG.window_s + 3:
                    thr = CFG.heuristic_low if bundle is None else 0.5
                    hits += (r["score"] >= thr) == true_state(truth[p], r["t"]); n += 1
        print(f"{name:9s}: agreement with hidden truth = {hits / max(n, 1):.2f} over {n} windows")
 
 
# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("demo")
    r = sub.add_parser("record"); r.add_argument("--host", required=True)
    r.add_argument("--label", choices=["attentive", "inattentive"], default=None)
    r.add_argument("--seconds", type=float, default=300); r.add_argument("--out", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--model", default="attention_rf.joblib")
    p = sub.add_parser("replay"); p.add_argument("--file", required=True)
    p.add_argument("--model", default=None); p.add_argument("--realtime", action="store_true")
    l = sub.add_parser("live"); l.add_argument("--host", required=True)
    l.add_argument("--model", default=None)
    e = sub.add_parser("explore"); e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--model", default="attention_gmm.joblib"); e.add_argument("--states", type=int, default=2)
    sub.add_parser("demo-unlabelled")
    args = ap.parse_args()
 
    if args.cmd is None:   # pressed Run without arguments -> use QUICK SETTINGS at the top
        if GLASSES_HOST:
            print(f"No command given -> live mode on {GLASSES_HOST} "
                  f"({MODEL_PATH or 'heuristic score, no model'})")
            asyncio.run(run_live(GLASSES_HOST, MODEL_PATH or None))
        else:
            print("No command given and GLASSES_HOST is empty -> running the offline demo.\n"
                  "Set GLASSES_HOST at the top of this file to go live, or pass a command "
                  "(run with -h to see them).\n")
            run_demo_unlabelled()
        return
 
    if args.cmd == "demo":
        run_demo()
    elif args.cmd == "record":
        asyncio.run(run_live(args.host, None, args.out, args.seconds, args.label))
    elif args.cmd == "train":
        sessions = []
        for path in args.data:
            first = json.loads(next(l for l in open(path, encoding="utf-8") if l.startswith("{")))
            label = first.get("label")
            if label not in ("attentive", "inattentive"):
                sys.exit(f"{path}: no label found (record with --label)")
            group = Path(path).stem.split("_")[0]   # filename prefix = participant id, e.g. P01_att.jsonl
            sessions.append((load_jsonl(path), int(label == "attentive"), group))
        train(sessions, args.model)
    elif args.cmd == "explore":
        explore(args.data, args.model, n_states=args.states)
    elif args.cmd == "demo-unlabelled":
        run_demo_unlabelled()
    elif args.cmd == "replay":
        run_replay(args.file, args.model, args.realtime)
    elif args.cmd == "live":
        asyncio.run(run_live(args.host, args.model))
 
 
if __name__ == "__main__":
    main()
 