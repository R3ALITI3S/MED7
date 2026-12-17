
# K-MEANS CLUSTERING FOR EYE-TRACKING DATA

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from Processing.DataSplit import load_all_labeled, get_folds, PROJECT_ROOT  # Loads the file DataSplit.py
from pathlib import Path

# CONFIGURATION
PROJECT_ROOT = Path(PROJECT_ROOT)

PROCESSED_DIR = PROJECT_ROOT / "Stage5" / "NewStage5Data"

OUTPUT_DIR = PROJECT_ROOT / "Stage6" / "ModelK"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load all participant feature files
df = load_all_labeled()

print("Combined dataset shape:", df.shape)
print("Participants:", df["participant_id"].nunique())

# Output directory
OUTPUT_PREFIX = "kmeans_eye_tracking"

# Number of clusters to test and everythin in the range of these two numbers
K_minimum = 2
K_maximum = 11

# Selected number of clusters
# Set to None to automatically select using silhouette score
OPTIMAL_K = None

RANDOM_STATE = 42 # the answer to the universe!

# FEATURE SELECTION
# the same as the other models
feature_columns = [

    # Fixation
    "fixation_count",
    "mean_fixation_duration",
    "mean_fixation_dispersion",

    # Saccade
    "saccade_count",
    "saccade_rate",
    "mean_saccade_velocity",
    "max_saccade_velocity",
    "mean_saccade_amplitude",

    # Blink
    "blink_count",
    "blink_rate",

    # Pupil
    "pupil_mean",
    "pupil_std",
    "max_pupil_dilation",
    "pupil_slope"
]


# LOAD DATA
print("\nLoading dataset...")

df = load_all_labeled(PROCESSED_DIR)

print("Dataset shape:", df.shape)

# Check whether all features exist - it does
missing_columns = [
    col for col in feature_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    ) # just a good in case

# Keep a copy of original data
results_df = df.copy()

# DATA PREPROCESSING
print("\nPreprocessing data...")

# Select clustering features
X = df[feature_columns].copy()

# Ensure all features are numeric
X = X.apply(pd.to_numeric, errors="coerce")

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# Remove features that contain no valid values
empty_columns = X.columns[X.isna().all()].tolist()

if empty_columns:
    raise ValueError(
        f"Features contain only missing values: {empty_columns}"
    )

# Impute missing values using median
X = X.fillna(X.median())

# Remove constant features
constant_columns = X.columns[
    X.nunique() <= 1
].tolist()

if constant_columns:
    print("Removing constant features:", constant_columns)
    X = X.drop(columns=constant_columns)

if X.shape[1] < 2:
    raise ValueError("At least two non-constant features are required.")

if len(X) < 3:
    raise ValueError("At least three observations are required.")

print("Features used:", list(X.columns))


# FEATURE STANDARDIZATION
print("\nStandardizing features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Save standardized data for reference
scaled_df = pd.DataFrame(
    X_scaled,
    columns=X.columns,
    index=df.index
)

# FIND OPTIMAL NUMBER OF CLUSTERS
print("\nEvaluating number of clusters...")
inertia = []
silhouette_scores = []

valid_k = range(
    K_minimum,
    min(K_maximum, len(X))
)

# start the model looking for clusters
for k in valid_k:
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    inertia.append(model.inertia_)

    score = silhouette_score(
        X_scaled,
        labels
    )

    silhouette_scores.append(score)

    print(
        f"K={k} | "
        f"Inertia={model.inertia_:.2f} | "
        f"Silhouette={score:.4f}"
    )


# PLOT ELBOW AND SILHOUETTE
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Elbow method
axes[0].plot(
    list(valid_k),
    inertia,
    marker="o",
    linewidth=2
)

axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of clusters (K)")
axes[0].set_ylabel("Inertia")
axes[0].grid(alpha=0.3)

# Silhouette score
axes[1].plot(
    list(valid_k),
    silhouette_scores,
    marker="o",
    linewidth=2
)

axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_PREFIX}_optimal_k.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# SELECT OPTIMAL K
if OPTIMAL_K is None:
    optimal_k = list(valid_k)[
        np.argmax(silhouette_scores)
    ]

else:
    optimal_k = OPTIMAL_K
    if optimal_k not in valid_k:
        raise ValueError(
            f"OPTIMAL_K must be between 2 and {len(X)-1}"
        )
print("\nSelected number of clusters:", optimal_k)



# TRAIN FINAL K-MEANS MODEL based on the optimal K
print("\nTraining final K-Means model...")

kmeans = KMeans(
    n_clusters=optimal_k,
    random_state=RANDOM_STATE,
    n_init=10
)

cluster_labels = kmeans.fit_predict(X_scaled)

# Add cluster labels to original dataset
results_df["cluster"] = cluster_labels


# EVALUATE FINAL MODEL
final_silhouette = silhouette_score(
    X_scaled,
    cluster_labels
)
# print the model evaluations
print("\nFinal model evaluation")
print("Number of clusters:", optimal_k)
print("Silhouette score:", round(final_silhouette, 4))
print("\nCluster distribution:")
print(
    results_df["cluster"]
    .value_counts()
    .sort_index()
)


# PCA DIMENSIONALITY REDUCTION = 2
# PC1: captures the largest amount of variance in the data.
# PC2: captures the second-largest amount of variance, independently of PC1.
print("\nPerforming PCA...")
pca = PCA(n_components=2)
# PCA identifies the two principal components and transforms the 14 standardised features into two new dimensions (for 2D plots)
X_pca = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)
pca_df["cluster"] = cluster_labels

print(
    "Explained variance ratio:",
    pca.explained_variance_ratio_
)

print(
    "Total explained variance:",
    round(pca.explained_variance_ratio_.sum(), 4)
)


# PCA CLUSTER VISUALIZATION
plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="cluster",
    palette="Set2",
    s=80,
    alpha=0.8
)

plt.title("K-Means Clustering of Eye-Tracking Data (PCA)")

plt.xlabel(
    f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)"
)

plt.ylabel(
    f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)"
)

plt.legend(title="Cluster")

plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_PREFIX}_pca.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# CLUSTER PROFILE ANALYSIS
print("\nCalculating cluster profiles...")

cluster_profiles = (
    results_df
    .groupby("cluster")[list(X.columns)]
    .mean()
)

print("\nCluster mean profiles:")

print(cluster_profiles.round(3))


# CLUSTER PROFILE HEATMAP

plt.figure(figsize=(14, 9))

sns.heatmap(
    cluster_profiles.T,
    annot=True,
    cmap="coolwarm",
    center=cluster_profiles.T.values.mean(),
    fmt=".2f",
    linewidths=0.5
)

plt.title("Eye-Tracking Feature Profiles per Cluster")

plt.xlabel("Cluster")

plt.ylabel("Eye-Tracking Features")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_PREFIX}_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# STANDARDIZED CLUSTER PROFILES

# Mean standardized feature values per cluster
standardized_profiles = (
    scaled_df.assign(cluster=cluster_labels)
    .groupby("cluster")
    .mean()
)

print("\nStandardized cluster profiles:")

print(standardized_profiles.round(3))


# STANDARDIZED PROFILE MAP
plt.figure(figsize=(14, 9))

sns.heatmap(
    standardized_profiles.T,
    annot=True,
    cmap="RdBu_r",
    center=0,
    fmt=".2f",
    linewidths=0.5
)

plt.title("Standardized Eye-Tracking Cluster Profiles")

plt.xlabel("Cluster")

plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_PREFIX}_standardized_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# CLUSTER SIZE ANALYSIS
cluster_sizes = (
    results_df["cluster"]
    .value_counts()
    .sort_index()
)

cluster_percentages = (
    cluster_sizes / len(results_df) * 100
)

cluster_summary = pd.DataFrame({
    "Count": cluster_sizes,
    "Percentage": cluster_percentages
})

print("\nCluster size summary:")

print(cluster_summary.round(2))

# SAVE RESULTS

print("\nSaving results...")

# Original dataset + cluster labels
results_df.to_csv(
    f"{OUTPUT_PREFIX}_results.csv",
    index=False
)

# Cluster mean profiles
cluster_profiles.to_csv(
    f"{OUTPUT_PREFIX}_cluster_profiles.csv"
)

# Standardized profiles
standardized_profiles.to_csv(
    f"{OUTPUT_PREFIX}_standardized_profiles.csv"
)

# PCA coordinates
pca_df.to_csv(
    f"{OUTPUT_PREFIX}_pca_coordinates.csv",
    index=False
)

# Cluster sizes
cluster_summary.to_csv(
    f"{OUTPUT_PREFIX}_cluster_summary.csv"
)

# Save model evaluation
evaluation_df = pd.DataFrame({
    "k": list(valid_k),
    "inertia": inertia,
    "silhouette_score": silhouette_scores
})

evaluation_df.to_csv(
    f"{OUTPUT_PREFIX}_model_evaluation.csv",
    index=False
)

# Save the trained K-Means model and scaler
joblib.dump(kmeans, OUTPUT_DIR / "kmeans_model.joblib")
joblib.dump(scaler, OUTPUT_DIR / "scaler.joblib")


# WELCOME TO PRINT LAND!
print("K-MEANS CLUSTERING COMPLETED")
print("Dataset observations:", len(df))
print("Features used:", len(X.columns))
print("Optimal K:", optimal_k)
print("Silhouette score:", round(final_silhouette, 4))
print("\nCluster distribution:")
print(cluster_summary.round(2))
print("\nGenerated files:")
# Output prints
print(f"- {OUTPUT_PREFIX}_results.csv")
print(f"- {OUTPUT_PREFIX}_cluster_profiles.csv")
print(f"- {OUTPUT_PREFIX}_standardized_profiles.csv")
print(f"- {OUTPUT_PREFIX}_pca_coordinates.csv")
print(f"- {OUTPUT_PREFIX}_cluster_summary.csv")
print(f"- {OUTPUT_PREFIX}_model_evaluation.csv")
print(f"- {OUTPUT_PREFIX}_optimal_k.png")
print(f"- {OUTPUT_PREFIX}_pca.png")
print(f"- {OUTPUT_PREFIX}_heatmap.png")
print(f"- {OUTPUT_PREFIX}_standardized_heatmap.png")

print("\nDone! :))")
