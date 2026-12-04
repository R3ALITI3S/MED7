
"""
attention_ml.py

Unsupervised Tobii Gaze Behaviour Analysis using K-Means.

Pipeline:
    1. Discover and load Tobii recordings
    2. Clean gaze data
    3. Extract gaze events and behavioural features
    4. Create sliding windows
    5. Split by recording session
    6. Impute and standardize features
    7. Select K using unsupervised evaluation metrics
    8. Train final K-Means model
    9. Evaluate on held-out recordings where possible
   10. Visualize cluster results
   11. Save model and clustered dataset
   12. Support live predictions

IMPORTANT:
    This is unsupervised learning.
    Cluster IDs are not validated attention labels.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

WINDOW_SECONDS = 4.0
STEP_SECONDS = 1.0

MIN_K = 3
MAX_K = 3

N_INIT = 20

# I-VT velocity threshold in normalized gaze-coordinate
# units per second. This is a starting heuristic, not a
# calibrated angular-velocity threshold.
IVT_VELOCITY_THRESHOLD = 0.15

MAX_GAP_SECONDS = 0.1

MIN_VALID_SAMPLES = 2

FEATURE_COLUMNS = [
    "gaze_x_mean",
    "gaze_y_mean",
    "gaze_x_std",
    "gaze_y_std",
    "gaze_x_range",
    "gaze_y_range",
    "gaze_dispersion",
    "gaze_velocity_mean",
    "gaze_velocity_std",
    "gaze_velocity_max",
    "fixation_count_per_s",
    "fixation_duration_mean",
    "fixation_duration_max",
    "saccade_count_per_s",
    "saccade_amplitude_mean",
    "saccade_velocity_mean",
    "pupil_mean",
    "pupil_std",
    "pupil_range",
    "tracking_valid_ratio",
    "sample_count",
]

OUTPUT_FILES = {
    "attention_model.joblib",
    "gaze_clusters.csv",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)

LOGGER = logging.getLogger("attention_ml")


# ============================================================
# 2. FILE DISCOVERY
# ============================================================

def find_gaze_files(data_dir: Path) -> list[Path]:
    """
    Recursively discover recordings.

    Supports unusual filenames, including files without
    extensions.

    Generated output files are excluded.
    """

    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory does not exist: {data_dir}"
        )

    files = []

    for path in data_dir.rglob("*"):

        if not path.is_file():
            continue

        if path.name.startswith("."):
            continue

        if path.name in OUTPUT_FILES:
            continue

        if path.suffix.lower() in {
            ".joblib", ".pkl", ".png", ".jpg",
            ".csv", ".xlsx", ".pdf",
        }:
            continue

        files.append(path)

    return sorted(files)


# ============================================================
# 3. GAZE FILE LOADING
# ============================================================

def get_pupil(data: dict) -> float:
    """Calculate average valid pupil diameter."""

    pupils = []

    for eye_name in ("eyeleft", "eyeright"):

        eye = data.get(eye_name)

        if not isinstance(eye, dict):
            continue

        try:
            value = float(eye.get("pupildiameter"))

            if np.isfinite(value) and value > 0:
                pupils.append(value)

        except (TypeError, ValueError):
            pass

    return float(np.mean(pupils)) if pupils else np.nan


def parse_gaze_record(item: dict) -> dict | None:
    """
    Extract one timestamped gaze record.

    Invalid gaze samples are retained as missing values
    so tracking quality can be measured.
    """

    if item.get("type") not in (None, "gaze"):
        return None

    data = item.get("data", item)

    if not isinstance(data, dict):
        return None

    timestamp = item.get("timestamp")

    if timestamp is None:
        timestamp = data.get("timestamp")

    try:
        timestamp = float(timestamp)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(timestamp):
        return None

    gx = np.nan
    gy = np.nan

    gaze2d = data.get("gaze2d")

    if isinstance(gaze2d, (list, tuple)) and len(gaze2d) >= 2:

        try:
            gx = float(gaze2d[0])
            gy = float(gaze2d[1])

            if not (
                np.isfinite(gx)
                and np.isfinite(gy)
                and 0 <= gx <= 1
                and 0 <= gy <= 1
            ):
                gx = np.nan
                gy = np.nan

        except (TypeError, ValueError):
            pass

    return {
        "timestamp": timestamp,
        "gaze_x": gx,
        "gaze_y": gy,
        "pupil": get_pupil(data),
    }


def load_gaze_file(path: Path) -> pd.DataFrame:
    """Read JSONL-style Tobii gaze recordings."""

    records = []

    with open(path, "r", encoding="utf-8-sig", errors="replace") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)

            except json.JSONDecodeError:
                LOGGER.debug(
                    "Invalid JSON: %s line %s",
                    path.name,
                    line_number,
                )
                continue

            if not isinstance(item, dict):
                continue

            record = parse_gaze_record(item)

            if record is not None:
                records.append(record)

    if not records:
        raise ValueError("No timestamped gaze records found.")

    df = pd.DataFrame(records)

    df = df.sort_values("timestamp")
    df = df.drop_duplicates(
        subset="timestamp",
        keep="last",
    ).reset_index(drop=True)

    df["time"] = (
        df["timestamp"] - df["timestamp"].iloc[0]
    )

    return df


# ============================================================
# 4. DATA CLEANING
# ============================================================

def clean_samples(df: pd.DataFrame) -> pd.DataFrame:
    """Clean gaze samples and pupil measurements."""

    df = df.copy()

    df = df.sort_values("time")
    df = df.drop_duplicates("time")
    df = df.reset_index(drop=True)

    # Physically implausible pupil values are treated
    # as missing rather than interpreted as real measurements.
    df.loc[
        (df["pupil"] < 1.5) | (df["pupil"] > 9.0),
        "pupil"
    ] = np.nan

    valid_gaze = (
        np.isfinite(df["gaze_x"])
        & np.isfinite(df["gaze_y"])
    )

    df["valid"] = valid_gaze

    return df


# ============================================================
# 5. GAZE EVENT DETECTION: I-VT
# ============================================================

def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive start/end indices of True runs."""

    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        return []

    groups = np.split(
        indices,
        np.where(np.diff(indices) != 1)[0] + 1,
    )

    return [
        (int(group[0]), int(group[-1]))
        for group in groups
        if len(group)
    ]


def detect_events(window: pd.DataFrame) -> dict:
    """
    Simple velocity-threshold event detection.

    Low velocity = fixation-like interval.
    High velocity = saccade-like interval.

    Intervals containing large timestamp gaps are excluded.
    """

    valid = window[
        window["valid"]
    ].copy()

    if len(valid) < 2:
        return {
            "velocities": np.array([]),
            "durations": np.array([]),
            "distances": np.array([]),
        }

    gx = valid["gaze_x"].to_numpy(float)
    gy = valid["gaze_y"].to_numpy(float)
    t = valid["time"].to_numpy(float)

    dt = np.diff(t)
    dx = np.diff(gx)
    dy = np.diff(gy)

    distance = np.sqrt(dx ** 2 + dy ** 2)

    valid_pairs = (
        (dt > 0)
        & (dt <= MAX_GAP_SECONDS)
    )

    velocity = np.full(len(dt), np.nan)

    velocity[valid_pairs] = (
        distance[valid_pairs] / dt[valid_pairs]
    )

    return {
        "velocities": velocity,
        "durations": dt,
        "distances": distance,
    }


# ============================================================
# 6. FEATURE EXTRACTION
# ============================================================

def extract_features(window: pd.DataFrame) -> dict | None:
    """
    Convert one raw gaze window into numerical features.

    The same function is used for offline training
    and live prediction.
    """

    valid = window[
        window["valid"]
    ].copy()

    if len(valid) < MIN_VALID_SAMPLES:
        return None

    gx = valid["gaze_x"].to_numpy(float)
    gy = valid["gaze_y"].to_numpy(float)

    timestamps = valid["time"].to_numpy(float)

    duration = max(
        timestamps[-1] - timestamps[0],
        1e-6,
    )

    # --------------------------------------------------------
    # Gaze position and variability
    # --------------------------------------------------------

    gaze_x_mean = float(np.mean(gx))
    gaze_y_mean = float(np.mean(gy))

    gaze_x_std = float(np.std(gx))
    gaze_y_std = float(np.std(gy))

    gaze_x_range = float(np.ptp(gx))
    gaze_y_range = float(np.ptp(gy))

    dispersion = float(
        np.mean(
            np.sqrt(
                (gx - gaze_x_mean) ** 2
                + (gy - gaze_y_mean) ** 2
            )
        )
    )

    # --------------------------------------------------------
    # Gaze movement
    # --------------------------------------------------------

    events = detect_events(window)

    velocity = events["velocities"]
    dt = events["durations"]
    distances = events["distances"]

    usable = np.isfinite(velocity)

    v = velocity[usable]
    d = dt[usable]
    dist = distances[usable]

    if len(v):

        velocity_mean = float(np.mean(v))
        velocity_std = float(np.std(v))
        velocity_max = float(np.max(v))

    else:

        velocity_mean = 0.0
        velocity_std = 0.0
        velocity_max = 0.0

    # --------------------------------------------------------
    # I-VT fixation and saccade features
    # --------------------------------------------------------

    fixation_mask = (
        np.isfinite(velocity)
        & (velocity <= IVT_VELOCITY_THRESHOLD)
    )

    saccade_mask = (
        np.isfinite(velocity)
        & (velocity > IVT_VELOCITY_THRESHOLD)
    )

    fixation_runs = contiguous_runs(fixation_mask)
    saccade_runs = contiguous_runs(saccade_mask)

    fixation_durations = [
        float(np.sum(dt[s:e + 1]))
        for s, e in fixation_runs
    ]

    saccade_amplitudes = [
        float(np.sum(distances[s:e + 1]))
        for s, e in saccade_runs
    ]

    saccade_velocities = [
        float(np.mean(velocity[s:e + 1]))
        for s, e in saccade_runs
    ]

    fixation_count = len(fixation_runs)
    saccade_count = len(saccade_runs)

    fixation_duration_mean = (
        float(np.mean(fixation_durations))
        if fixation_durations else 0.0
    )

    fixation_duration_max = (
        float(np.max(fixation_durations))
        if fixation_durations else 0.0
    )

    saccade_amplitude_mean = (
        float(np.mean(saccade_amplitudes))
        if saccade_amplitudes else 0.0
    )

    saccade_velocity_mean = (
        float(np.mean(saccade_velocities))
        if saccade_velocities else 0.0
    )

    # --------------------------------------------------------
    # Pupil features
    # --------------------------------------------------------

    pupil = window["pupil"].to_numpy(float)
    pupil = pupil[np.isfinite(pupil)]

    if len(pupil):

        pupil_mean = float(np.mean(pupil))
        pupil_std = float(np.std(pupil))
        pupil_range = float(np.ptp(pupil))

    else:

        pupil_mean = np.nan
        pupil_std = np.nan
        pupil_range = np.nan

    # --------------------------------------------------------
    # Tracking quality
    # --------------------------------------------------------

    tracking_ratio = (
        len(valid) / len(window)
        if len(window) else 0.0
    )

    return {

        "gaze_x_mean": gaze_x_mean,
        "gaze_y_mean": gaze_y_mean,

        "gaze_x_std": gaze_x_std,
        "gaze_y_std": gaze_y_std,

        "gaze_x_range": gaze_x_range,
        "gaze_y_range": gaze_y_range,

        "gaze_dispersion": dispersion,

        "gaze_velocity_mean": velocity_mean,
        "gaze_velocity_std": velocity_std,
        "gaze_velocity_max": velocity_max,

        "fixation_count_per_s": fixation_count / duration,
        "fixation_duration_mean": fixation_duration_mean,
        "fixation_duration_max": fixation_duration_max,

        "saccade_count_per_s": saccade_count / duration,
        "saccade_amplitude_mean": saccade_amplitude_mean,
        "saccade_velocity_mean": saccade_velocity_mean,

        "pupil_mean": pupil_mean,
        "pupil_std": pupil_std,
        "pupil_range": pupil_range,

        "tracking_valid_ratio": tracking_ratio,

        "sample_count": len(valid),
    }


# ============================================================
# 7. WINDOW GENERATION
# ============================================================

def create_windows(
    df: pd.DataFrame,
    source_file: str,
) -> pd.DataFrame:
    """Create overlapping windows from one recording."""

    rows = []

    df = clean_samples(df)

    end_time = float(df["time"].iloc[-1])

    start = 0.0

    while start + WINDOW_SECONDS <= end_time + 1e-9:

        stop = start + WINDOW_SECONDS

        window = df[
            (df["time"] >= start)
            & (df["time"] < stop)
        ]

        if len(window) >= MIN_VALID_SAMPLES:

            features = extract_features(window)

            if features is not None:

                features.update({
                    "start_seconds": start,
                    "end_seconds": stop,
                    "source_file": source_file,
                })

                rows.append(features)

        start += STEP_SECONDS

    return pd.DataFrame(rows)


# ============================================================
# 8. DATASET CREATION
# ============================================================

def create_dataset(data_dir: Path) -> pd.DataFrame:
    """Load all recordings and construct the feature dataset."""

    files = find_gaze_files(data_dir)

    if not files:
        raise FileNotFoundError(
            f"No recording files found in {data_dir}"
        )

    datasets = []

    LOGGER.info("Found %s candidate files.", len(files))

    for path in files:

        LOGGER.info("Processing %s", path.name)

        try:

            raw = load_gaze_file(path)

            windows = create_windows(
                raw,
                path.name,
            )

            if windows.empty:
                LOGGER.warning(
                    "No usable windows in %s",
                    path.name,
                )
                continue

            datasets.append(windows)

            LOGGER.info(
                "%s: %s windows",
                path.name,
                len(windows),
            )

        except Exception as exc:

            LOGGER.warning(
                "Skipping %s: %s",
                path.name,
                exc,
            )

    if not datasets:
        raise ValueError(
            "No usable gaze windows were generated."
        )

    dataset = pd.concat(
        datasets,
        ignore_index=True,
    )

    LOGGER.info(
        "Created %s windows from %s recordings.",
        len(dataset),
        len(datasets),
    )

    return dataset


# ============================================================
# 9. TRAIN / TEST SPLIT BY RECORDING
# ============================================================

def split_recordings(dataset: pd.DataFrame):
    """
    Split by source recording, not individual windows.

    This prevents overlapping windows from the same
    recording appearing in both train and test.

    With only one recording, a genuinely independent
    recording-level test is impossible.
    """

    groups = dataset["source_file"].to_numpy()

    unique_groups = np.unique(groups)

    if len(unique_groups) < 2:

        LOGGER.warning(
            "Only one recording found. "
            "No independent recording-level test is possible."
        )

        return (
            dataset.copy(),
            pd.DataFrame(),
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(
            dataset,
            groups=groups,
        )
    )

    train = dataset.iloc[train_idx].copy()
    test = dataset.iloc[test_idx].copy()

    LOGGER.info(
        "Train: %s windows from %s recordings",
        len(train),
        train["source_file"].nunique(),
    )

    LOGGER.info(
        "Test: %s windows from %s recordings",
        len(test),
        test["source_file"].nunique(),
    )

    return train, test


# ============================================================
# 10. PREPROCESSING
# ============================================================

def build_preprocessing():
    """Create the numerical preprocessing pipeline."""

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])


# ============================================================
# 11. K-MEANS MODEL SELECTION
# ============================================================

def evaluate_kmeans_candidates(
    X: np.ndarray,
    min_k: int = MIN_K,
    max_k: int = MAX_K,
) -> tuple[pd.DataFrame, int]:
    """
    Compare multiple K-Means configurations.

    Selection is based on the highest silhouette score.
    Other metrics are retained as diagnostics.
    """

    results = []

    upper_k = min(
        max_k,
        len(X) - 1,
    )

    if upper_k < min_k:
        raise ValueError(
            "Not enough training windows to compare clusters."
        )

    for k in range(min_k, upper_k + 1):

        LOGGER.info("Evaluating K = %s", k)

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=N_INIT,
        )

        labels = model.fit_predict(X)

        if len(np.unique(labels)) < 2:
            continue

        sample_size = min(10000, len(X))

        silhouette = silhouette_score(
            X,
            labels,
            sample_size=sample_size,
            random_state=RANDOM_STATE,
        )

        db_score = davies_bouldin_score(
            X,
            labels,
        )

        ch_score = calinski_harabasz_score(
            X,
            labels,
        )

        results.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette": float(silhouette),
            "davies_bouldin": float(db_score),
            "calinski_harabasz": float(ch_score),
        })

    if not results:
        raise ValueError(
            "No valid K-Means clustering configurations found."
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "silhouette",
        ascending=False,
    )

    best_k = int(
        results_df.iloc[0]["k"]
    )

    LOGGER.info(
        "Selected K = %s using silhouette score.",
        best_k,
    )

    return results_df, best_k


# ============================================================
# 12. PLOTS
# ============================================================

def create_plots(
    dataset: pd.DataFrame,
    labels: np.ndarray,
    transformed: np.ndarray,
    evaluation: pd.DataFrame,
    plot_dir: Path,
):
    """Generate clustering and diagnostic visualizations."""

    plot_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    profile = dataset.copy()
    profile["cluster"] = labels

    clusters = sorted(
        profile["cluster"].unique()
    )

    # --------------------------------------------------------
    # Elbow method
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        evaluation["k"],
        evaluation["inertia"],
        marker="o",
    )

    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Inertia")
    ax.set_title("K-Means Elbow Method")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(plot_dir / "elbow_method.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # Silhouette score
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        evaluation["k"],
        evaluation["silhouette"],
        marker="o",
    )

    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("K-Means Model Selection")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(plot_dir / "silhouette_scores.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # Davies-Bouldin score
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        evaluation["k"],
        evaluation["davies_bouldin"],
        marker="o",
    )

    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Davies-Bouldin score")
    ax.set_title("Cluster Separation")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(plot_dir / "davies_bouldin_scores.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # PCA
    # --------------------------------------------------------

    pca = PCA(n_components=2)

    reduced = pca.fit_transform(transformed)

    fig, ax = plt.subplots(figsize=(9, 7))

    scatter = ax.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.65,
        s=18,
    )

    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("K-Means Gaze Behaviour Clusters")

    fig.colorbar(
        scatter,
        ax=ax,
        label="Cluster",
    )

    fig.tight_layout()
    fig.savefig(plot_dir / "gaze_pca_clusters.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # Cluster distribution
    # --------------------------------------------------------

    counts = profile["cluster"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))

    counts.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of windows")
    ax.set_title("Cluster Distribution")

    fig.tight_layout()

    from pathlib import Path

    output_path = Path(plot_dir) / "cluster_distribution.png"

    print("Plot directory:", repr(str(output_path.parent)))
    print("Directory exists:", output_path.parent.exists())
    print("Is directory:", output_path.parent.is_dir())

    # Test whether Windows can create a file there
    test_path = output_path.parent / "write_test.tmp"

    with open(test_path, "w") as f:
        f.write("test")

    test_path.unlink()

    print("Directory write test: successful")

    fig.savefig(
        str(output_path),
        dpi=150,
        format="png",
        bbox_inches="tight"
    )

    plt.close(fig)


    # --------------------------------------------------------
    # Feature profiles
    # --------------------------------------------------------

    means = profile.groupby("cluster")[FEATURE_COLUMNS].mean()

    fig, ax = plt.subplots(figsize=(15, 7))

    means.T.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title("Mean Gaze Features by Cluster")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean value")
    ax.tick_params(axis="x", rotation=70)

    fig.tight_layout()
    fig.savefig(plot_dir / "cluster_feature_profiles.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # Standardized cluster heatmap
    # --------------------------------------------------------

    normalized = (
        means - means.mean(axis=0)
    ) / means.std(axis=0).replace(0, 1)

    fig, ax = plt.subplots(figsize=(15, 8))

    image = ax.imshow(
        normalized.T,
        aspect="auto",
        cmap="RdBu_r",
    )

    ax.set_xticks(range(len(clusters)))
    ax.set_xticklabels(clusters)

    ax.set_yticks(range(len(FEATURE_COLUMNS)))
    ax.set_yticklabels(FEATURE_COLUMNS)

    ax.set_xlabel("Cluster")
    ax.set_title("Standardized Cluster Feature Profiles")

    fig.colorbar(
        image,
        ax=ax,
        label="Standard deviations from feature mean",
    )

    fig.tight_layout()
    fig.savefig(plot_dir / "cluster_feature_heatmap.png", dpi=150)
    plt.close(fig)

    # --------------------------------------------------------
    # Feature distributions
    # --------------------------------------------------------

    n_cols = 3
    n_rows = int(np.ceil(len(FEATURE_COLUMNS) / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(17, 4 * n_rows),
        squeeze=False,
    )

    for i, feature in enumerate(FEATURE_COLUMNS):

        ax = axes[i // n_cols, i % n_cols]

        values = [
            profile.loc[
                profile["cluster"] == c,
                feature,
            ].dropna()
            for c in clusters
        ]

        ax.boxplot(
            values,
            tick_labels=[str(c) for c in clusters],
            showfliers=False,
        )

        ax.set_title(feature)
        ax.set_xlabel("Cluster")

    for i in range(len(FEATURE_COLUMNS), n_rows * n_cols):
        axes[i // n_cols, i % n_cols].axis("off")

    fig.suptitle("Feature Distributions by Cluster")

    fig.tight_layout()
    fig.savefig(
        plot_dir / "cluster_feature_distributions.png",
        dpi=150,
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Cluster timeline, separately for each recording
    # --------------------------------------------------------

    for filename, group in profile.groupby("source_file"):

        fig, ax = plt.subplots(figsize=(12, 4))

        ax.scatter(
            group["end_seconds"],
            group["cluster"],
            c=group["cluster"],
            cmap="viridis",
            s=20,
        )

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Cluster")
        ax.set_title(f"Gaze Cluster Timeline: {filename}")

        ax.grid(alpha=0.2)

        fig.tight_layout()

        safe_name = "".join(
            c if c.isalnum() or c in "-_" else "_"
            for c in Path(filename).stem
        )

        fig.savefig(
            plot_dir / f"timeline_{safe_name}.png",
            dpi=150,
        )

        plt.close(fig)

# ============================================================
# 13. CLUSTER PROFILE AND PROMINENT FEATURE ANALYSIS
# ============================================================

def analyse_clusters(
    dataset: pd.DataFrame,
    cluster_centers: np.ndarray,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Analyse each cluster and identify its most prominent features.

    Cluster centres are expressed in standardized feature space.

    Positive values:
        Feature is higher than the overall dataset average.

    Negative values:
        Feature is lower than the overall dataset average.

    Absolute magnitude:
        Indicates how strongly the feature distinguishes
        the cluster from the overall dataset.

    These are descriptive differences, not validated
    psychological attention measurements.
    """

    profile = dataset.groupby("cluster")[FEATURE_COLUMNS].mean()

    print("\\n" + "=" * 75)
    print("GAZE BEHAVIOUR CLUSTER PROFILES")
    print("=" * 75)

    print("\\nMean feature values:")
    print(profile.round(4).to_string())

    print("\\nCluster sizes:")
    print(
        dataset["cluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------
    # Standardized cluster-centre analysis
    # --------------------------------------------------------

    prominence_rows = []

    for cluster_id, centre in enumerate(cluster_centers):

        cluster_features = pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "standardized_value": centre,
        })

        # Rank features by absolute deviation from the
        # overall dataset average.
        cluster_features["prominence"] = (
            cluster_features["standardized_value"].abs()
        )

        cluster_features = cluster_features.sort_values(
            "prominence",
            ascending=False,
        )

        print("\\n" + "-" * 75)
        print(f"CLUSTER {cluster_id} — MOST PROMINENT FEATURES")
        print("-" * 75)

        for rank, (_, row) in enumerate(
            cluster_features.head(top_n).iterrows(),
            start=1,
        ):

            value = row["standardized_value"]

            direction = (
                "HIGHER"
                if value > 0
                else "LOWER"
                if value < 0
                else "AVERAGE"
            )

            print(
                f"{rank}. {row['feature']:<30} "
                f"{direction:<8} "
                f"({value:+.2f} SD)"
            )

            prominence_rows.append({
                "cluster": cluster_id,
                "rank": rank,
                "feature": row["feature"],
                "standardized_value": float(value),
                "prominence": float(row["prominence"]),
                "direction": direction,
            })

    prominence_df = pd.DataFrame(prominence_rows)

    print("\\n" + "=" * 75)
    print(
        "Interpretation: prominent features describe how each "
        "cluster differs from the overall dataset."
    )
    print(
        "Cluster IDs are unsupervised behavioural groupings, "
        "not validated attention labels."
    )
    print("=" * 75)

    return prominence_df

# ============================================================
# 14. TRAINING
# ============================================================

def train(
    data_dir: Path,
    model_path: Path,
    csv_path: Path,
    plot_dir: Path,
):
    """Execute the complete unsupervised learning pipeline."""

    LOGGER.info("=" * 60)
    LOGGER.info("UNSUPERVISED TOBII GAZE ANALYSIS")
    LOGGER.info("=" * 60)

    # 1. Create dataset
    dataset = create_dataset(data_dir)

    X_train, X_test = split_recordings(dataset)

    X_train_features = X_train[FEATURE_COLUMNS].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # 2. Fit preprocessing on training recordings only
    preprocessing = build_preprocessing()

    transformed_train = preprocessing.fit_transform(
        X_train_features
    )

    # 3. Select K
    evaluation, best_k = evaluate_kmeans_candidates(
        transformed_train,
    )

    print("\nK-Means model selection:")
    print(evaluation.round(4).to_string(index=False))

    # 4. Evaluate the selected model on held-out recordings
    test_metrics = None

    if not X_test.empty:

        test_X = X_test[FEATURE_COLUMNS].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        transformed_test = preprocessing.transform(test_X)

        test_model = KMeans(
            n_clusters=best_k,
            random_state=RANDOM_STATE,
            n_init=N_INIT,
        )

        test_model.fit(transformed_train)

        test_labels = test_model.predict(transformed_test)

        test_metrics = {
            "test_inertia": float(
                test_model.inertia_
            ),
            "test_cluster_counts": {
                str(k): int(np.sum(test_labels == k))
                for k in range(best_k)
            },
        }

        if (
            1 < len(np.unique(test_labels)) < len(test_labels)
        ):
            test_metrics["test_silhouette"] = float(
                silhouette_score(
                    transformed_test,
                    test_labels,
                )
            )
        else:
            test_metrics["test_silhouette"] = None

        LOGGER.info(
            "Held-out recording evaluation: %s",
            test_metrics,
        )

    # 5. Fit final preprocessing and model on all recordings
    #
    # K is selected using the training split. Once selected,
    # refit the final model using all available windows.

    final_preprocessing = build_preprocessing()

    X_all = dataset[FEATURE_COLUMNS].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    transformed_all = final_preprocessing.fit_transform(X_all)

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )

    labels = final_model.fit_predict(transformed_all)

    # 6. Save clustered windows
    output = dataset.copy()

    output["cluster"] = labels

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        csv_path,
        index=False,
    )

    # 7. Generate visualizations
    create_plots(
        dataset,
        labels,
        transformed_all,
        evaluation,
        plot_dir,
    )

    # 8. Cluster profiles and prominent features
    prominence_df = analyse_clusters(
        output,
        final_model.cluster_centers_,
        top_n=5,
    )

    # Save prominent features to CSV
    prominence_path = csv_path.parent / "cluster_prominent_features.csv"

    prominence_df.to_csv(
        prominence_path,
        index=False,
    )

    LOGGER.info(
        "Cluster prominent features saved: %s",
        prominence_path,
    )

    # 9. Save model bundle
    bundle = {
        "type": "unsupervised_kmeans_gaze",
        "model": final_model,
        "preprocessing": final_preprocessing,
        "feature_columns": FEATURE_COLUMNS,
        "window_seconds": WINDOW_SECONDS,
        "step_seconds": STEP_SECONDS,
        "n_clusters": best_k,
        "ivt_velocity_threshold": IVT_VELOCITY_THRESHOLD,
        "max_gap_seconds": MAX_GAP_SECONDS,
        "model_selection": evaluation.to_dict("records"),
        "test_metrics": test_metrics,
        "note": (
            "Unsupervised gaze behaviour clusters. "
            "Cluster IDs are not validated psychological "
            "attention labels."
        ),
    }

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        bundle,
        model_path,
    )

    LOGGER.info("Model saved: %s", model_path)
    LOGGER.info("CSV saved: %s", csv_path)
    LOGGER.info("Plots saved: %s", plot_dir)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Recordings: {dataset['source_file'].nunique()}")
    print(f"Windows: {len(dataset)}")
    print(f"Selected clusters: {best_k}")
    print(f"Model: {model_path}")
    print(f"CSV: {csv_path}")
    print(f"Plots: {plot_dir}")

    return bundle


# ============================================================
# 15. MODEL LOADING
# ============================================================

def load_model(model_path: Path) -> dict:
    """Load a previously trained K-Means model."""

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    bundle = joblib.load(model_path)

    if bundle.get("type") != "unsupervised_kmeans_gaze":
        raise ValueError("Invalid K-Means model bundle.")

    return bundle


# ============================================================
# 16. LIVE PREDICTION
# ============================================================

class LiveAttention:
    """
    Predict gaze-behaviour clusters from incoming Tobii samples.

    Feed one gaze sample at a time using push().

    The returned integer is a K-Means cluster ID, not
    a validated attention label.
    """

    def __init__(self, bundle: dict):

        self.bundle = bundle

        self.preprocessing = bundle["preprocessing"]
        self.model = bundle["model"]

        self.feature_columns = bundle["feature_columns"]

        self.window_seconds = float(
            bundle["window_seconds"]
        )

        self.step_seconds = float(
            bundle["step_seconds"]
        )

        self.ivt_threshold = float(
            bundle["ivt_velocity_threshold"]
        )

        self.samples = deque()

        self.recording_start = None
        self.next_window_start = None

    def push(
        self,
        sample: dict,
        timestamp: float,
    ) -> dict | None:
        """Add one gaze sample and predict when a window is ready."""

        try:
            timestamp = float(timestamp)
        except (TypeError, ValueError):
            return None

        if not np.isfinite(timestamp):
            return None

        record = parse_gaze_record({
            "type": "gaze",
            "timestamp": timestamp,
            "data": sample.get("data", sample),
        })

        if record is None:
            return None

        if self.recording_start is None:

            self.recording_start = timestamp
            self.next_window_start = 0.0

        relative_time = timestamp - self.recording_start

        if relative_time < 0:
            return None

        self.samples.append({
            "time": relative_time,
            "timestamp": timestamp,
            "gaze_x": record["gaze_x"],
            "gaze_y": record["gaze_y"],
            "pupil": record["pupil"],
        })

        result = None

        while (
            relative_time >=
            self.next_window_start + self.window_seconds
        ):

            start = self.next_window_start
            stop = start + self.window_seconds

            window = pd.DataFrame([
                item for item in self.samples
                if start <= item["time"] < stop
            ])

            if len(window):

                window["valid"] = (
                    np.isfinite(window["gaze_x"])
                    & np.isfinite(window["gaze_y"])
                )

                features = extract_features(window)

                if features is not None:

                    X = pd.DataFrame(
                        [features],
                        columns=self.feature_columns,
                    )

                    transformed = self.preprocessing.transform(X)

                    cluster = int(
                        self.model.predict(transformed)[0]
                    )

                    result = {
                        "cluster": cluster,
                        "state": f"Cluster {cluster}",
                        "score": None,
                        "timestamp": timestamp,
                        "window_start": start,
                        "window_end": stop,
                    }

            self.next_window_start += self.step_seconds

        # Keep only samples needed for the next window.
        while (
            self.samples
            and self.samples[0]["time"] < self.next_window_start
        ):
            self.samples.popleft()

        return result


# ============================================================
# 17. COMMAND LINE
# ============================================================

def main():

    project_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Unsupervised Tobii gaze analysis using K-Means."
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=project_dir / "data",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=project_dir / "attention_model.joblib",
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=project_dir / "gaze_clusters.csv",
    )

    parser.add_argument(
        "--plots",
        type=Path,
        default=project_dir / "plots",
    )

    args = parser.parse_args()

    train(
        data_dir=args.data,
        model_path=args.model,
        csv_path=args.csv,
        plot_dir=args.plots,
    )


if __name__ == "__main__":
    main()
