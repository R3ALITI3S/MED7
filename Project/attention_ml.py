"""
attention_ml.py — supervised attention-STATE classifier for Tobii Glasses 3 + YOLO (MED7).

The three states come from your AOI definitions (AOI = the detected screen / Mirokai, i.e.
whatever YOLO finds), measured in a short sliding window (default 4 s, within your 3-5 s):

    attentive          >= 70 % of the valid eye data on an AOI
    losing_attention   30 - 70 %   (more fixations and more gaze spread)
    distracted         <  30 %     (lots of head movement, few fixations on screen / Mirokai)

HOW IT IS "ML" AND NOT JUST THE RULE
------------------------------------
* The AOI rule gives every window a LABEL automatically (weak supervision: no hand labelling).
* The classifier is then trained on features that do NOT contain the AOI ratio ("gaze" feature
  set): fixation count / duration, saccades, gaze spread, pupil change, blinks and head
  movement. It must learn to recognise the states from eye + head behaviour alone, so it is
  also useful where there is no object detector, and it can be tested honestly.
* The "gaze+aoi" feature set also gets the AOI features. That is circular (the label is a
  function of aoi_ratio) and is only reported as a ceiling / sanity check.

PIPELINE (Hands-On ML ch. 2 workflow)
-------------------------------------
 load -> clean -> I-VT events -> window features -> weak labels -> TRAIN / VAL / TEST split
 -> pick the best model on VAL -> refit on TRAIN+VAL -> evaluate ONCE on TEST -> save.

Splits are made by PARTICIPANT (or, with few recordings, by time blocks with a purge gap):
windows overlap by 75 %, so a random split of windows would leak and give fake accuracy.

Only scikit-learn tools from Hands-On ML are used: Pipeline, SimpleImputer, StandardScaler,
LogisticRegression, SVC, RandomForestClassifier, clone, f1/recall/accuracy, confusion_matrix.

Usage
-----
  python attention_ml.py demo                                  # synthetic end-to-end test
  python attention_ml.py train --data P01_*.jsonl P02_*.jsonl ... --features gaze
  python attention_ml.py replay --file P01_session.jsonl --model attention_ml.joblib

Recordings come from glasses_yolo_attention.py (it logs gaze + AOI hit + head speed).
Name files  <participant>_<anything>.jsonl  (e.g. P03_run1.jsonl): the prefix is the participant.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import tempfile
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)   # newer sklearn warns about SVC(probability=True)

from attention_model import (COLUMNS, FEATURES as BASE_FEATURES, Config, _runs, detect_events,
                             parse_sample, window_features, load_jsonl, make_windows,
                             PersonBaseline, CLUSTER_FEATURES, heuristic_score)

from pathlib import Path

DATA_DIR = Path("/home/development/Desktop/MED7/MED7/Project/data")

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
CLASSES = ["distracted", "losing_attention", "attentive"]      # label 0 / 1 / 2
LABEL_HI, LABEL_LO = 0.70, 0.30                                  # your AOI thresholds
HEAD_HIGH = 20.0           # deg/s: head moving "a lot"
MIN_YOLO_COVER = 0.8       # drop windows where YOLO results were missing for >20 % of samples
SCENE_FOV = (95.0, 63.0)   # Glasses 3 scene camera field of view (deg, horizontal x vertical)

HEAD_FEATURES = ["head_mean", "head_p90", "head_high_ratio"]
AOI_FEATURES = ["aoi_ratio", "aoi_fix_ratio", "aoi_fix_count_per_s", "aoi_switches_per_s",
                "aoi_longest_off_s"]
GAZE_FEATURES = BASE_FEATURES + ["blink_flag"] + HEAD_FEATURES
FEATURE_SETS = {"gaze": GAZE_FEATURES, "gaze+aoi": GAZE_FEATURES + AOI_FEATURES}


def default_cfg(window_s: float = 4.0) -> Config:
    return Config(window_s=window_s, step_s=1.0)


def label_from_ratio(r: float, hi: float = LABEL_HI, lo: float = LABEL_LO) -> int:
    return 2 if r >= hi else 1 if r >= lo else 0


# --------------------------------------------------------------------------------------
# 1. LOAD + CLEAN
# --------------------------------------------------------------------------------------
def load_session(path: str | Path) -> pd.DataFrame:
    """Reads a recording made by glasses_yolo_attention.py:
         {"type":"gaze","timestamp":t,"data":{...},"aoi":"tv"|null,"yolo":true}
         {"type":"head","timestamp":t,"speed":deg_per_s}
    and returns one row per gaze sample with aoi (bool), yolo (bool) and head (deg/s)."""
    rows, ht, hv = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("{"):
                continue
            m = json.loads(line)
            kind = m.get("type", "gaze")
            if kind == "gaze":
                r = parse_sample(m)
                r["aoi"] = m.get("aoi") is not None
                r["yolo"] = bool(m.get("yolo", False))
                rows.append(r)
            elif kind == "head" and np.isfinite(m.get("speed", np.nan)):
                ht.append(m["timestamp"]); hv.append(m["speed"])
    if not rows:
        raise ValueError(f"no gaze samples in {path}")
    df = pd.DataFrame(rows, columns=COLUMNS + ["aoi", "yolo"])
    df["head"] = np.interp(df["t"], ht, hv) if ht else np.nan
    return df


def clean_samples(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocessing / cleaning (Hands-On ML ch. 2): sort, drop duplicate or non-increasing
    timestamps, remove physically impossible pupil sizes (-> NaN, later imputed), and treat
    non-finite gaze as lost. Gaze outside the scene image stays VALID (the person is looking
    away) but can never be on an AOI."""
    df = df.sort_values("t").drop_duplicates("t").reset_index(drop=True)
    for c in ("pupil_l", "pupil_r"):
        df.loc[(df[c] < 1.5) | (df[c] > 9.0), c] = np.nan      # mm; blinks/noise
    bad = ~np.isfinite(df[["gx", "gy", "dx", "dy", "dz"]].to_numpy(float)).all(axis=1)
    df.loc[bad & df["valid"], "valid"] = False
    df["valid"] = df["valid"].astype(bool)
    off = ~(df["gx"].between(0, 1) & df["gy"].between(0, 1))
    df.loc[off, "aoi"] = False
    return df


# --------------------------------------------------------------------------------------
# 2. FEATURES (one window of raw samples -> one feature row). Used OFFLINE and LIVE.
# --------------------------------------------------------------------------------------
def detect_blinks(ev: pd.DataFrame, cfg: Config) -> int:
    """Number of blinks in the window = tracker-loss runs of 80-500 ms.
    >>> This is the hook for your own blink-detection script: replace the body. <<<"""
    dt = 1 / cfg.sample_rate_hz
    lost = (ev["event"].to_numpy() == "lost")
    return sum(1 for s, e in _runs(lost) if 0.08 <= (e - s + 1) * dt <= 0.5)


def featurize_window(raw: pd.DataFrame, baseline: float, cfg: Config) -> dict | None:
    """raw: samples of ONE window (columns COLUMNS + aoi, yolo, head). None if unusable."""
    if len(raw) < 0.6 * cfg.window_s * cfg.sample_rate_hz:
        return None                                             # gap in the recording
    ev = detect_events(raw, cfg)
    f = window_features(ev, baseline, cfg)
    if f is None:
        return None
    dur = ev["t"].iloc[-1] - ev["t"].iloc[0]
    valid = ev["valid"].to_numpy(bool)
    n_blink = detect_blinks(ev, cfg)
    f["blink_count_per_s"] = n_blink / dur
    f["blink_flag"] = int(n_blink > 0)                          # blink 0/1

    h = ev["head"].to_numpy(float); h = h[np.isfinite(h)]       # head movement (deg/s)
    f["head_mean"] = float(h.mean()) if len(h) else 0.0
    f["head_p90"] = float(np.percentile(h, 90)) if len(h) else 0.0
    f["head_high_ratio"] = float((h > HEAD_HIGH).mean()) if len(h) else 0.0

    aoi = ev["aoi"].to_numpy(bool)
    use = valid & ev["yolo"].to_numpy(bool)
    a = aoi[use]
    f["yolo_cover"] = float(ev["yolo"].mean())
    f["aoi_ratio"] = float(a.mean()) if len(a) else np.nan
    fix = ev["event"].to_numpy() == "fix"
    f["aoi_fix_ratio"] = float(aoi[fix].mean()) if fix.any() else 0.0
    f["aoi_fix_count_per_s"] = sum(aoi[s:e + 1].mean() > 0.5 for s, e in _runs(fix)) / dur
    f["aoi_switches_per_s"] = float(np.sum(a[1:] != a[:-1])) / dur if len(a) > 1 else 0.0
    off_runs = [(e - s + 1) / cfg.sample_rate_hz for s, e in _runs(~a)] if len(a) else [0.0]
    f["aoi_longest_off_s"] = float(max(off_runs)) if off_runs else 0.0
    return f


def build_windows(df: pd.DataFrame, group: str, session: str, cfg: Config) -> pd.DataFrame:
    """Slide the window over a session; label every window from its AOI ratio."""
    df = clean_samples(df)
    ts = df["t"].to_numpy()
    pupil = df[["pupil_l", "pupil_r"]].mean(axis=1).to_numpy()
    t0 = ts[0]
    rows, start = [], t0
    while start + cfg.window_s <= ts[-1]:
        te = start + cfg.window_s
        i0, i1 = np.searchsorted(ts, start, "left"), np.searchsorted(ts, te, "right")
        # pupil baseline = median over the first 30 s seen so far (identical in live mode)
        j = np.searchsorted(ts, min(te, t0 + 30), "right")
        base = np.nanmedian(pupil[:j]) if np.isfinite(pupil[:j]).any() else np.nan
        f = featurize_window(df.iloc[i0:i1], base, cfg)
        if f is not None and f["yolo_cover"] >= MIN_YOLO_COVER and np.isfinite(f["aoi_ratio"]):
            f.update(group=group, session=session, t_end=te, label=label_from_ratio(f["aoi_ratio"]))
            rows.append(f)
        start += cfg.step_s
    return pd.DataFrame(rows)


def build_dataset(paths: list[str], cfg: Config) -> pd.DataFrame:
    parts = []
    for p in paths:
        stem = Path(p).stem
        W = build_windows(load_session(p), stem.split("_")[0], stem, cfg)
        print(f"  {stem:28s} {len(W):5d} windows  " +
              " ".join(f"{CLASSES[k][:4]}={int((W.label == k).sum())}" for k in range(3)))
        parts.append(W)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------
# 3. SPLIT: train / validation / test  (no leakage between overlapping windows)
# --------------------------------------------------------------------------------------
def split_dataset(W: pd.DataFrame, strategy: str, fractions=(0.6, 0.2, 0.2), seed=0,
                  cfg: Config | None = None) -> pd.Series:
    """Returns a Series of 'train' / 'val' / 'test' / 'drop' aligned with W.

    group: whole PARTICIPANTS go to one split (tests generalisation to NEW people).
    time : within each session, first 60 % train | next 20 % val | last 20 % test, and the
           windows overlapping a boundary are dropped (purge gap = one window length).
           Only use this with few recordings; it does not test new people."""
    cfg = cfg or default_cfg()
    groups = np.array(sorted(W["group"].unique()))
    if strategy == "auto":
        strategy = "group" if len(groups) >= 6 else "time"
    split = pd.Series("drop", index=W.index)

    if strategy == "group":
        rng = np.random.default_rng(seed)
        n = len(groups)
        n_te, n_va = max(1, round(n * fractions[2])), max(1, round(n * fractions[1]))
        best, best_score = None, (-1, -1)
        for _ in range(500):          # find a shuffle where every split sees the classes
            perm = rng.permutation(groups)
            parts = {"test": perm[:n_te], "val": perm[n_te:n_te + n_va], "train": perm[n_te + n_va:]}
            counts = [W.loc[W["group"].isin(g), "label"].nunique() for g in parts.values()]
            score = (min(counts), sum(counts))
            if score > best_score:
                best, best_score = parts, score
            if min(counts) == 3:
                break
        for name, g in best.items():
            split[W["group"].isin(g)] = name
        print("split by participant -> " + "; ".join(f"{k}: {[str(x) for x in v]}" for k, v in best.items()))
    else:
        for _, idx in W.groupby("session").groups.items():
            t = W.loc[idx, "t_end"]
            t_lo, t_hi = t.min() - cfg.window_s, t.max()
            b1 = t_lo + fractions[0] * (t_hi - t_lo)
            b2 = t_lo + (fractions[0] + fractions[1]) * (t_hi - t_lo)
            split[idx[(t <= b1).to_numpy()]] = "train"
            split[idx[((t >= b1 + cfg.window_s) & (t <= b2)).to_numpy()]] = "val"
            split[idx[(t >= b2 + cfg.window_s).to_numpy()]] = "test"
        print("split by time blocks inside each session (purge gap = 1 window)")
    return split


# --------------------------------------------------------------------------------------
# 4. MODELS (all from Hands-On ML) + validation-based selection
# --------------------------------------------------------------------------------------
def candidates(seed: int = 0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    def pipe(clf):
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler()), ("clf", clf)])
    out = []
    for C in (0.1, 1, 10):                                    # softmax regression (ch. 4)
        out.append(("logreg", {"C": C},
                    pipe(LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))))
    for C, g in itertools.product((1, 10), ("scale", 0.01)):  # RBF SVM (ch. 5)
        out.append(("svm", {"C": C, "gamma": g},
                    pipe(SVC(C=C, gamma=g, probability=True, class_weight="balanced",
                             random_state=seed))))
    for leaf, mf in itertools.product((1, 5, 15), ("sqrt", 0.5)):   # random forest (ch. 7)
        out.append(("forest", {"min_samples_leaf": leaf, "max_features": mf},
                    pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf,
                                                max_features=mf, class_weight="balanced_subsample",
                                                random_state=seed, n_jobs=-1))))
    return out


def macro_f1(y, p) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0))


def run_training(W: pd.DataFrame, feature_set="gaze", strategy="auto", seed=0,
                 cfg: Config | None = None, model_path: str | None = None) -> dict:
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score
    import joblib

    cfg = cfg or default_cfg()
    feats = FEATURE_SETS[feature_set]
    W = W.assign(split=split_dataset(W, strategy, seed=seed, cfg=cfg))
    tr, va, te = (W[W["split"] == s] for s in ("train", "val", "test"))
    for name, d in (("train", tr), ("val", va), ("test", te)):
        print(f"  {name:5s} {len(d):5d} windows  " +
              " ".join(f"{CLASSES[k][:4]}={int((d.label == k).sum())}" for k in range(3)))
    if min(len(tr), len(va), len(te)) == 0 or tr["label"].nunique() < 2:
        raise SystemExit("A split is empty / has one class: record more sessions or participants.")

    # --- model selection on the VALIDATION set only ---
    results = []
    for name, params, est in candidates(seed):
        est.fit(tr[feats], tr["label"])
        results.append((macro_f1(va["label"], est.predict(va[feats])), name, params, est))
    results.sort(key=lambda r: -r[0])
    print(f"\nValidation macro-F1 (features: {feature_set}, {len(feats)} features), top 5 of {len(results)}:")
    for s, name, params, _ in results[:5]:
        print(f"  {s:.3f}  {name} {params}")
    val_f1, name, params, best = results[0]
    train_f1 = macro_f1(tr["label"], best.predict(tr[feats]))
    print(f"\nSelected: {name} {params} | train F1 {train_f1:.3f} vs val F1 {val_f1:.3f}"
          f"{'  <-- big gap = overfitting' if train_f1 - val_f1 > 0.15 else ''}")

    # --- refit on train+val, then touch the TEST set exactly once ---
    trva = pd.concat([tr, va])
    final = clone(best).fit(trva[feats], trva["label"])
    pred = final.predict(te[feats])
    majority = trva["label"].mode()[0]
    base_pred = np.full(len(te), majority)
    print("\n================ TEST SET (used once) ================")
    print(classification_report(te["label"], pred, labels=[0, 1, 2], target_names=CLASSES,
                                digits=3, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(te["label"], pred, labels=[0, 1, 2]),
                      index=[f"true {c}" for c in CLASSES], columns=[f"pred {c[:6]}" for c in CLASSES])
    print(cm.to_string())
    metrics = {"test_macro_f1": macro_f1(te["label"], pred),
               "test_accuracy": float(accuracy_score(te["label"], pred)),
               "test_macro_recall": float(recall_score(te["label"], pred, average="macro",
                                                       labels=np.unique(te["label"]), zero_division=0)),
               "baseline_majority_macro_f1": macro_f1(te["label"], base_pred),
               "val_macro_f1": val_f1, "train_macro_f1": train_f1,
               "model": name, "params": {k: str(v) for k, v in params.items()}}
    print(f"\nTEST macro-F1 {metrics['test_macro_f1']:.3f} | accuracy {metrics['test_accuracy']:.3f} | "
          f"majority-class baseline macro-F1 {metrics['baseline_majority_macro_f1']:.3f}")

    # --- what does the model use? (random-forest importances, ch. 7) ---
    rf = RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced_subsample",
                                random_state=seed, n_jobs=-1)
    rf.fit(trva[feats].fillna(trva[feats].median()), trva["label"])
    imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)
    print("\nMost important features (diagnostic forest):\n" + imp.head(8).round(3).to_string())

    # --- do the windows really look like your definitions? ---
    chk = W.groupby("label")[["aoi_ratio", "fix_count_per_s", "aoi_fix_count_per_s",
                              "dispersion_x", "dispersion_y", "head_mean"]].mean()
    chk.index = [CLASSES[i] for i in chk.index]
    print("\nDefinition check, mean per label (expect: distracted = lots of head movement + few "
          "AOI fixations; losing = more spread):\n" + chk.round(3).to_string())

    if model_path:
        joblib.dump({"type": "ml3", "model": final, "features": feats, "classes": CLASSES,
                     "feature_set": feature_set, "cfg": cfg.__dict__, "metrics": metrics}, model_path)
        print(f"\nSaved model -> {model_path}")
    return metrics


# --------------------------------------------------------------------------------------
# 5. LIVE ESTIMATOR (same featurize_window code as training -> no train/serve mismatch)
# --------------------------------------------------------------------------------------
def load_bundle(path: str) -> dict:
    import joblib
    b = joblib.load(path)
    if b.get("type") != "ml3":
        raise ValueError(f"{path} is not an attention_ml.py model (train one with `attention_ml.py train`).")
    return b


@dataclass
class LiveAttentionML:
    """Feed one gaze sample at a time. With bundle=None only the AOI RULE is evaluated."""
    bundle: dict | None = None
    cfg: Config | None = None
    ema: float = 0.5
    buf: deque = field(default_factory=deque)
    _t_first: float | None = None
    _last: float = -np.inf
    _base: list = field(default_factory=list)
    _p: np.ndarray | None = None

    def __post_init__(self):
        if self.cfg is None:
            self.cfg = Config(**self.bundle["cfg"]) if self.bundle else default_cfg()

    def push(self, gaze: dict, ts: float, aoi: str | None = None, yolo_ok: bool = False,
             head: float | None = None) -> dict | None:
        row = parse_sample(gaze, ts)
        row["aoi"], row["yolo"] = aoi is not None, bool(yolo_ok)
        row["head"] = np.nan if head is None else head
        t = row["t"]
        if self._t_first is None:
            self._t_first = t
        self.buf.append(row)
        while self.buf and self.buf[0]["t"] < t - self.cfg.window_s:
            self.buf.popleft()
        pv = [v for v in (row["pupil_l"], row["pupil_r"]) if v == v and 1.5 <= v <= 9.0]
        if t - self._t_first <= 30 and pv:
            self._base.append(sum(pv) / len(pv))
        if t - self._t_first < self.cfg.window_s or t - self._last < self.cfg.step_s:
            return None
        self._last = t
        raw = clean_samples(pd.DataFrame(list(self.buf), columns=COLUMNS + ["aoi", "yolo", "head"]))
        f = featurize_window(raw, float(np.median(self._base)) if self._base else np.nan, self.cfg)
        if f is None or not np.isfinite(f["aoi_ratio"]) and self.bundle is None:
            return {"t": t, "score": None, "state": "no data (eyes / YOLO not available)"}
        out = {"t": t, "aoi_ratio": f["aoi_ratio"], "rule": CLASSES[label_from_ratio(f["aoi_ratio"])]
               if np.isfinite(f["aoi_ratio"]) else None, "score": None, "probs": None}
        if self.bundle is None:
            out["state"] = out["rule"]
            out["score"] = f["aoi_ratio"]
            return out
        X = pd.DataFrame([f])[self.bundle["features"]]
        pr = self.bundle["model"].predict_proba(X)[0]
        full = np.zeros(3)
        full[np.asarray(self.bundle["model"].classes_, int)] = pr
        self._p = full if self._p is None else self.ema * full + (1 - self.ema) * self._p
        out.update(probs=self._p.copy(), raw=float(full[2]),
                   state=CLASSES[int(self._p.argmax())],
                   score=float(self._p[2] + 0.5 * self._p[1]))
        return out


def run_replay(path: str, model_path: str | None):
    est = LiveAttentionML(load_bundle(model_path) if model_path else None)
    head = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("{"):
                continue
            m = json.loads(line)
            if m.get("type") == "head":
                head = m["speed"]
            elif m.get("type", "gaze") == "gaze":
                r = est.push(m["data"], m["timestamp"], m.get("aoi"), m.get("yolo", False), head)
                if r and r.get("aoi_ratio") is not None:
                    p = "" if r["probs"] is None else " p=" + "/".join(f"{x:.2f}" for x in r["probs"])
                    print(f"[{r['t']:.1f}] AOI {r['aoi_ratio']:.0%} rule={r['rule']:<16} model={r['state']}{p}")



# --------------------------------------------------------------------------------------
# 6. UNSUPERVISED MODE FOR RAW TOBII GAZE JSONL (no AOI / YOLO / labels required)
# --------------------------------------------------------------------------------------
def find_gaze_files(data: list[str]) -> list[Path]:
    """Expand files and directories into JSONL/TXT recordings, recursively."""
    found: list[Path] = []
    for item in data:
        path = Path(item).expanduser()
        if path.is_dir():
            found.extend(p for p in path.rglob('*') if p.is_file() and
                         p.suffix.lower() in {'.jsonl', '.json', '.txt'})
        elif path.is_file():
            found.append(path)
        else:
            # Keep shell-style globs usable even when the shell did not expand them.
            import glob
            found.extend(Path(x) for x in glob.glob(item, recursive=True) if Path(x).is_file())
    # Stable de-duplication and skip generated outputs.
    skip = {'gaze_clusters.csv'}
    return sorted({p.resolve() for p in found if p.name not in skip and
                   not p.name.endswith('_clusters.csv')})


def run_unsupervised(data: list[str], model_path: str, output_csv: str,
                     n_states: int = 3, window_s: float = 4.0,
                     step_s: float = 1.0, sample_rate_hz: float = 50.0,
                     seed: int = 0) -> pd.DataFrame:
    """Cluster raw gaze-only recordings. No AOI, YOLO, head data or labels are needed.

    Cluster IDs are discovered from gaze behaviour. Their descriptive ordering is based
    on the existing literature-inspired heuristic and is explicitly not ground truth.
    """
    from sklearn.mixture import GaussianMixture
    import joblib

    paths = find_gaze_files(data)
    if not paths:
        raise SystemExit(f'No .jsonl/.json/.txt recordings found under: {data}')
    cfg = Config(sample_rate_hz=sample_rate_hz, window_s=window_s, step_s=step_s)
    rows: list[dict] = []
    for path in paths:
        try:
            raw = load_jsonl(path)
            windows = make_windows(raw, cfg)
            if len(windows) < max(3, n_states):
                print(f'  skip {path.name}: only {len(windows)} usable windows; '
                      f'need at least {max(3, n_states)} (record a longer session)')
                continue
            # Use the first baseline_s seconds where possible; fall back to all windows
            # for short recordings so a usable per-session baseline can still be estimated.
            first_t = windows['t_end'].min()
            baseline_windows = windows[windows['t_end'] <= first_t + cfg.baseline_s]
            if len(baseline_windows) < 3:
                baseline_windows = windows
            baseline = PersonBaseline.fit(baseline_windows)
            for _, row in windows.iterrows():
                f = row.to_dict()
                z = baseline.z(f)
                rows.append({'file': str(path), 'session': path.stem,
                             't_end': float(f['t_end']),
                             **{k: z[k] for k in CLUSTER_FEATURES}})
            print(f'  {path.name:32s} {len(windows):5d} gaze windows')
        except Exception as exc:
            print(f'  skip {path}: {exc}')

    if not rows:
        raise SystemExit('No usable windows found. Each recording needs several seconds '
                         'of valid gaze samples; a 2-sample example is not enough.')
    Z = pd.DataFrame(rows)
    X = Z[CLUSTER_FEATURES].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0.0)
    if len(X) < n_states:
        raise SystemExit(f'Only {len(X)} usable windows for {n_states} clusters.')
    gmm = GaussianMixture(n_components=n_states, covariance_type='diag', n_init=5,
                          random_state=seed, reg_covar=1e-5)
    Z['cluster'] = gmm.fit_predict(X.to_numpy())
    Z['heuristic_score'] = [heuristic_score(r) for r in Z[CLUSTER_FEATURES].to_dict('records')]

    # The model's integer cluster IDs are arbitrary. Rank clusters by the heuristic score
    # so the CSV has readable provisional descriptions without pretending they are labels.
    rank = Z.groupby('cluster')['heuristic_score'].mean().sort_values()
    names = {int(c): ('lower_attention_like' if i == 0 else
                      'higher_attention_like' if i == len(rank)-1 else
                      'intermediate_attention_like') for i, c in enumerate(rank.index)}
    Z['state_description'] = Z['cluster'].map(names)
    Z.to_csv(output_csv, index=False)
    bundle = {'type': 'gaze_gmm', 'model': gmm, 'features': CLUSTER_FEATURES,
              'n_states': n_states, 'config': cfg.__dict__,
              'cluster_descriptions': names,
              'note': 'Unsupervised gaze-behaviour clusters; descriptions are heuristic, not validated attention labels.'}
    joblib.dump(bundle, model_path)

    print(f'\nProcessed {len(paths)} candidate files -> {len(Z)} windows')
    print('Cluster profiles (mean heuristic score; higher is only more attention-like):')
    print(Z.groupby(['cluster', 'state_description'])['heuristic_score'].agg(['count', 'mean']).round(3).to_string())
    print(f'\nSaved clusters -> {output_csv}')
    print(f'Saved unsupervised model -> {model_path}')
    print('IMPORTANT: these are gaze-pattern clusters, not verified psychological attention states.')
    return Z



def main():

    print("=" * 65)
    print("MED7 - UNSUPERVISED GAZE ATTENTION ANALYSIS")
    print("=" * 65)

    # Find all participant recordings
    data_files = sorted(DATA_DIR.glob("Participant_*_GZ"))

    if not data_files:
        raise SystemExit(
            f"No participant recordings found in {DATA_DIR}"
        )

    print(f"\nFound {len(data_files)} participant recordings:")

    for path in data_files:
        if path.is_file():
            print(f"  {path.name} ({path.stat().st_size / (1024*1024):.2f} MB)")
        else:
            print(f"  {path.name} (directory)")

    # Check that all participant recordings are files
    invalid = [p for p in data_files if not p.is_file()]

    if invalid:
        raise SystemExit(
            "Some participant paths are directories. "
            "Please check the data structure."
        )

    print("\nStarting unsupervised gaze analysis...")

    # Run Gaussian Mixture Model clustering
    results = run_unsupervised(
        data=[str(p) for p in data_files],
        model_path="gaze_gmm.joblib",
        output_csv="gaze_clusters.csv",
        n_states=3,
        window_s=4.0,
        step_s=1.0,
        sample_rate_hz=50.0,
        seed=0
    )

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nParticipant results:")

    for participant, group in results.groupby("session"):
        print(
            f"{participant}: "
            f"{len(group)} windows, "
            f"{group['cluster'].nunique()} clusters"
        )

    print("\nOutput files:")
    print("  gaze_clusters.csv")
    print("  gaze_gmm.joblib")

    print("\nRemember: clusters represent gaze behaviour patterns,")
    print("not clinically validated attention states.")


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
