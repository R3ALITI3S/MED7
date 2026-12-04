"""Attention assessment from eye-tracking glasses data.

ML methods follow Geron, Hands-On Machine Learning, 2nd ed. (chapter noted).
Signal cleaning and fixation detection are eye-tracking steps NOT from the book.

  No labels yet:  python attention_pipeline.py data.csv
  With labels:    python attention_pipeline.py data.csv --labels labels.csv
  labels.csv:     participant,start,end,attention   (seconds; attention = 0 or 1)
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Starting values: tune these for your glasses and task
WINDOW_S, STEP_S = 10.0, 5.0
PUPIL_MIN, PUPIL_MAX = 1.5, 9.0      # mm
MAX_PUPIL_SPEED = 20.0               # mm/s, faster changes are artefacts
SACCADE_DEG_S = 100.0                # head-mounted, so head motion adds velocity
MIN_FIX_S, MAX_GAP_S = 0.10, 0.075
MIN_VALID = 0.5                      # minimum share of valid gaze in a window

PUPILS = ["eyeleft.pupildiameter", "eyeright.pupildiameter"]
DIRS = [f"eye{s}.gazedirection_{a}" for s in ("left", "right") for a in "xyz"]
GAZE2D = ["gaze2d_x", "gaze2d_y"]


# ---------- 1. Cleaning (causal: only past samples, so it also works live) ----------
def clean(df):
    df = df[df["type"] == "gaze"].copy()
    num = df.columns.drop(["type", "participant"])
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df = (df.dropna(subset=["timestamp", "participant"])
            .drop_duplicates(["participant", "timestamp"])
            .sort_values(["participant", "timestamp"])
            .reset_index(drop=True))

    for col in PUPILS:
        df[col + "_raw"] = df[col]          # kept for blink detection

    outside = ~df[GAZE2D].apply(lambda c: c.between(0, 1))
    df.loc[outside.any(axis=1), GAZE2D] = np.nan

    for col in PUPILS:
        df.loc[~df[col].between(PUPIL_MIN, PUPIL_MAX), col] = np.nan
        dt = df.groupby("participant")["timestamp"].diff()
        speed = df.groupby("participant")[col].diff().abs() / dt
        df.loc[speed > MAX_PUPIL_SPEED, col] = np.nan

    df["pupil"] = df[PUPILS].mean(axis=1)   # uses one eye if the other is missing
    return df


# ---------- 2. Blink detection (project blink script, not from the book) ----------
def detect_blinks(df):
    """Input: one participant's samples. Output: array of 0/1 per sample.

    Heuristic, not validated against video. Uses the RAW pupil values, because
    clean() removes the sudden drops that mark a blink. The centred windows look
    about 1.5 s ahead, so live use needs that much delay.
    """
    time = df["timestamp"].to_numpy(float)
    ratios, missing = [], []
    for col in PUPILS:
        pupil = df[col + "_raw"].replace(0, np.nan)
        # 151 samples is about a 3 s baseline at 50 Hz
        baseline = pupil.rolling(151, center=True, min_periods=30).median()
        ratios.append((pupil / baseline).rolling(3, center=True, min_periods=1).median())
        missing.append(pupil.isna())

    # Both pupils below 80% of baseline, or both missing
    candidate = (((ratios[0] < 0.80) & (ratios[1] < 0.80))
                 | (missing[0] & missing[1])).to_numpy()
    edges = np.diff(np.r_[False, candidate, False].astype(int))

    merged = []
    for start, end in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if merged and start - merged[-1][1] <= 3:      # join nearby intervals
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    blink = np.zeros(len(df), dtype=int)
    period = np.median(np.diff(time))
    for start, end in merged:
        if 0.03 <= time[end - 1] + period - time[start] <= 0.30:
            blink[start:end] = 1
    return blink


# ---------- 3. Event detection: velocity-threshold fixations ----------
def gaze_velocity(df):
    """Angular speed (deg/s) of the mean gaze direction of both eyes."""
    d = df[DIRS].to_numpy(float).reshape(len(df), 2, 3)
    count = (~np.isnan(d)).sum(axis=1)
    v = np.where(count > 0, np.nansum(d, axis=1) / np.maximum(count, 1), np.nan)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    cos = np.clip((v[1:] * v[:-1]).sum(axis=1), -1, 1)
    dt = np.diff(df["timestamp"].to_numpy())
    vel = np.r_[np.nan, np.degrees(np.arccos(cos)) / dt]
    vel[np.r_[False, dt > MAX_GAP_S]] = np.nan
    return vel


def detect_events(df):
    df = df.reset_index(drop=True)
    df["blink"] = detect_blinks(df)
    df.loc[df["blink"] == 1, "pupil"] = np.nan   # keep blinks out of pupil features
    df["velocity"] = gaze_velocity(df)
    fix = (df["velocity"] < SACCADE_DEG_S) & (df["blink"] == 0)
    run = (fix != fix.shift()).cumsum()
    t = df["timestamp"]
    length = t.groupby(run).transform("max") - t.groupby(run).transform("min")
    df["fix_id"] = run.where(fix & (length >= MIN_FIX_S))
    df["saccade"] = (df["velocity"] >= SACCADE_DEG_S) & (df["blink"] == 0)
    return df


# ---------- 4. Feature engineering per time window ----------
def window_features(w):
    t = w["timestamp"]
    durations = t.groupby(w["fix_id"]).agg(lambda s: s.max() - s.min())
    pupil = w[["timestamp", "pupil"]].dropna()
    slope = change = np.nan
    if len(pupil) > 10:
        slope = np.polyfit(pupil["timestamp"], pupil["pupil"], 1)[0]
        k = len(pupil) // 4
        change = pupil["pupil"].iloc[-k:].mean() - pupil["pupil"].iloc[:k].mean()
    blink_starts = ((w["blink"] == 1) & (w["blink"].shift(fill_value=0) == 0)).sum()
    return {
        "fixation_count": len(durations),
        "fixation_mean_dur": durations.mean() if len(durations) else 0.0,
        "fixation_time_share": durations.sum() / WINDOW_S,
        "saccade_share": w["saccade"].mean(),
        "velocity_median": w["velocity"].median(),
        "pupil_mean": pupil["pupil"].mean(),
        "pupil_std": pupil["pupil"].std(),
        "pupil_change": change,
        "pupil_slope": slope,
        "has_blink": int(w["blink"].max()),
        "blink_count": int(blink_starts),
        "gaze_x_std": w["gaze2d_x"].std(),
        "gaze_y_std": w["gaze2d_y"].std(),
    }


def build_features(raw):
    rows = []
    for participant, group in clean(raw).groupby("participant"):
        g = detect_events(group)
        t = g["timestamp"]
        expected = WINDOW_S / t.diff().median()
        for start in np.arange(t.min(), t.max() - WINDOW_S + 1e-9, STEP_S):
            w = g[(t >= start) & (t < start + WINDOW_S)]
            if w["velocity"].notna().sum() < MIN_VALID * expected:
                continue
            rows.append({"participant": participant, "start": start,
                         "end": start + WINDOW_S, **window_features(w)})
    return pd.DataFrame(rows)


def add_labels(feats, labels):
    """A window gets a label only if it lies fully inside one labelled interval."""
    feats = feats.copy()
    feats["attention"] = np.nan
    for r in labels.itertuples():
        inside = ((feats["participant"] == r.participant)
                  & (feats["start"] >= r.start) & (feats["end"] <= r.end))
        feats.loc[inside, "attention"] = r.attention
    return feats.dropna(subset=["attention"])


# ---------- 5. Machine learning ----------
def make_pipeline(model):
    return Pipeline([("imputer", SimpleImputer(strategy="median")),   # ch. 2
                     ("scaler", StandardScaler()),                    # ch. 2
                     ("model", model)])


CANDIDATES = {
    "logistic": (LogisticRegression(class_weight="balanced", max_iter=1000),   # ch. 4
                 {"model__C": [0.01, 0.1, 1, 10]}),
    "svm_rbf": (SVC(class_weight="balanced"),                                  # ch. 5
                {"model__C": [0.1, 1, 10], "model__gamma": [0.01, 0.1, 1]}),
    "forest": (RandomForestClassifier(class_weight="balanced", random_state=42),  # ch. 7
               {"model__n_estimators": [200], "model__max_depth": [3, 6, None]}),
}


def tune(X, y):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)  # ch. 3
    searches = {name: GridSearchCV(make_pipeline(m), grid, cv=cv, scoring="f1").fit(X, y)
                for name, (m, grid) in CANDIDATES.items()}           # ch. 2
    best = max(searches, key=lambda n: searches[n].best_score_)
    return best, searches[best].best_estimator_


def train_supervised(data, features):
    people = data["participant"].unique()
    if len(people) < 3 or data["attention"].nunique() != 2:
        raise SystemExit("Need labelled windows with both classes from at least 3 participants.")
    truth, pred = [], []
    # Hold out one whole participant at a time (manual CV with clone, ch. 3).
    # Model choice happens inside the training part only, so the test stays unseen.
    for person in people:
        train, test = data[data["participant"] != person], data[data["participant"] == person]
        _, best = tune(train[features], train["attention"])
        model = clone(best).fit(train[features], train["attention"])
        p = model.predict(test[features])
        print(f"  held out {person}: F1 = {f1_score(test['attention'], p, zero_division=0):.2f}")
        truth.extend(test["attention"])
        pred.extend(p)
    print("Confusion matrix:\n", confusion_matrix(truth, pred))
    print(f"precision {precision_score(truth, pred, zero_division=0):.2f}  "
          f"recall {recall_score(truth, pred, zero_division=0):.2f}  "
          f"F1 {f1_score(truth, pred, zero_division=0):.2f}")
    name, model = tune(data[features], data["attention"])
    print("Final model:", name)
    return model


def explore_unsupervised(feats, features):
    """No labels: find groups of similar windows (ch. 9). Clusters are NOT attention levels."""
    prep = make_pipeline("passthrough")
    X = prep.fit_transform(feats[features])
    scores = {}
    for k in range(2, min(7, len(X))):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        scores[k] = (silhouette_score(X, km.labels_), km)
    k = max(scores, key=lambda i: scores[i][0])
    score, km = scores[k]
    feats = feats.assign(cluster=km.labels_)
    print(f"k = {k}, silhouette = {score:.2f}")
    print(feats.groupby("cluster")[features].mean().T.round(3))
    return feats, {"prep": prep, "kmeans": km}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--labels")
    args = ap.parse_args()

    feats = build_features(pd.read_csv(args.data))
    if len(feats) < 10:
        raise SystemExit(f"Only {len(feats)} usable windows; record more data.")
    features = [c for c in feats.columns if c not in ("participant", "start", "end")]

    if args.labels:
        data = add_labels(feats, pd.read_csv(args.labels))
        model = train_supervised(data, features)
        joblib.dump({"model": model, "features": features}, "attention_model.pkl")
    else:
        feats, model = explore_unsupervised(feats, features)
        joblib.dump({**model, "features": features}, "attention_clusters.pkl")
    feats.to_csv("features.csv", index=False)


if __name__ == "__main__":
    main()