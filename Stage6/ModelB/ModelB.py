import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from Processing.DataSplit import load_all_labeled, get_folds, PROJECT_ROOT  # Loads the file DataSplit.py
from sklearn.metrics import roc_auc_score
import joblib
from sklearn.dummy import DummyClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve

(PROJECT_ROOT / "Stage6" / "ModelB").mkdir(parents=True, exist_ok=True)

# Load all participant data from the preprocessing directory
df = load_all_labeled()

# Maps each task phase to the AOI the participant was supposed to focus on.
# "Introduction" has no defined focus, so it maps to None and gets excluded below.
TASK_TO_AOI = {
    "Introduction": None,
    "Explain Topic 1": "Robot",
    "Explain Topic 2": "Robot",
    "Correct in Neo4J": "TV",
    "Correct in Neo4J again": "TV",
}

df["expected_aoi"] = df["task"].map(TASK_TO_AOI)

unmapped = df.loc[~df["task"].isin(TASK_TO_AOI.keys()), "task"].unique()
if len(unmapped) > 0:
    print(f"WARNING: unmapped task values found, dropping their rows: {unmapped}")

df = df[df["expected_aoi"].notna()].copy()

# Task-relevant = they were looking at the AOI the current task phase called for.
df["task_relevance"] = np.where(
    df["dominant_aoi"] == df["expected_aoi"],
    "Relevant",
    "Irrelevant"
)


feature_columns = [
    # AOI
    "robot_dwell_ratio",
    "robot_ratio",
    "tv_ratio",
    "robot_mean_dwell",
    "tv_mean_dwell",

    #Fixation
    "fixation_count",
    "mean_fixation_duration",
    "mean_fixation_dispersion",

    #Saccade
    "saccade_count",
    "saccade_rate",
    "mean_saccade_velocity",
    "max_saccade_velocity",
    "mean_saccade_amplitude",

    #Blink
    "blink_count",
    "blink_rate",

    #Pupil
    "pupil_mean",
    "pupil_std",
    "max_pupil_dilation",
    "pupil_slope"
]
#Model A
LABEL_COL = "task_relevance"
CLASS_LABELS = ["Relevant", "Irrelevant"]

# Build the feature matrix (X), the target labels (y), and the participant ID for each row (groups)
# groups is what lets us split by participant rather than randomly, further down.
X = df[feature_columns].to_numpy()
y = df[LABEL_COL].to_numpy()

# get_folds() returns a list of (train_indices, test_indices) pairs one pair per held-out participant, using Leave-One-Subject-Out (LOSO).
# Each fold trains on every participant except one, then tests on that one, simulating how the model would perform on someone it has never seen
folds = get_folds(df, group_col="participant_id", method="loso")

scores = []  # will hold one accuracy score per held-out participant
f1_macro_scores = []
roc_auc_scores = []
#Used for DummyClassifier results
dummy_scores = []
dummy_f1_scores = []
#Used for confusion matrix
all_y_preds = []
all_y_trues = []
#Used for plotting accuracy and f1-score
participant_ids = []

# A single Random Forest, this is intentionally kept simple for the baseline, since the goal here is a fast, interpretable model we can read feature importances out of, not maximum accuracy.
# SimpleImputer fills missing values (median) before the forest sees them.
# class_weight="balanced" compensates for attention classes likely not being evenly distributed (e.g. far more "screen" samples than "robot").
rf_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    )
)

feature_importances = []

mean_fpr = np.linspace(0, 1, 100)
tprs = []  # one interpolated TPR curve per fold

# Loop over every fold (every participant held out in turn),
# train fresh on everyone else, and evaluate purely on the one held-out participant.
for train_idx, test_idx in folds:
    dummy = DummyClassifier(strategy="most_frequent")
    participant = df.iloc[test_idx]["participant_id"].iloc[0]
    participant_ids.append(participant) #For accuracy and f1-score
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    dummy.fit(X_train, y_train)

    dummy_pred = dummy.predict(X_test)
    dummy_scores.append(dummy.score(X_test, y_test))
    dummy_f1_scores.append(f1_score(y_test, dummy_pred, average="macro", labels=["Relevant", "Irrelevant"], zero_division=0))
    rf_pipeline.fit(X_train, y_train)

    rf = rf_pipeline.named_steps["randomforestclassifier"]

    feature_importances.append(
        rf.feature_importances_
    )
    print(f"\n===== Participant {participant} =====")

    y_pred = rf_pipeline.predict(X_test)
    all_y_preds.extend(y_pred)
    all_y_trues.extend(y_test)

    # Calculate ROC-AUC for binary classification
    # Only possible when both classes are present in the test fold

    if len(np.unique(y_test)) == 2 and len(rf_pipeline.classes_) == 2:
        y_prob = rf_pipeline.predict_proba(X_test)[:, 1]

        roc_auc = roc_auc_score(
            y_test == rf_pipeline.classes_[1],
            y_prob
        )

        roc_auc_scores.append(roc_auc)

        print(f"Fold ROC-AUC: {roc_auc:.3f}")

        # Collect this fold's ROC curve, resampled onto a common FPR grid
        # so folds with different sample counts can be averaged.
        fpr, tpr, _ = roc_curve(y_test == rf_pipeline.classes_[1], y_prob)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)

    # Precision/recall/F1 per class,
    # so we can see if the model is weaker on one attention category (e.g. "neither") than the others.
    print(classification_report(y_test, y_pred))

    score = rf_pipeline.score(X_test, y_test)
    scores.append(score)

    print(f"Held-out participant fold accuracy: {score:.3f}")

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:")
    print(cm)

    f1_macro_scores.append(
        f1_score(
            y_test,
            y_pred,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0
        )
    )
    print(f"Fold Macro-F1: {f1_macro_scores[-1]:.3f}")
#ROC-AUC curve
if tprs:
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(tprs, axis=0)
    tpr_upper = np.minimum(mean_tpr + std_tpr, 1)
    tpr_lower = np.maximum(mean_tpr - std_tpr, 0)

    plt.figure(figsize=(7, 6))
    for tpr in tprs:
        plt.plot(mean_fpr, tpr, color="gray", alpha=0.3, linewidth=1)

    plt.plot(
        mean_fpr, mean_tpr, color="steelblue", linewidth=2,
        label=f"Mean ROC (AUC = {np.mean(roc_auc_scores):.3f} \u00b1 {np.std(roc_auc_scores):.3f})"
    )
    plt.fill_between(mean_fpr, tpr_lower, tpr_upper, color="steelblue", alpha=0.2, label="\u00b1 1 std. dev.")
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.6, label="Chance")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Model B (Task Relevance) - LOSO ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / "Stage6" / "ModelB" / "ROC_Curve.png", dpi=300, bbox_inches="tight")
    plt.show()
else:
    print("ROC curve could not be plotted: no fold had both classes present in its test set.")

#Confusion matrix for each AOI
class_labels = CLASS_LABELS
cm_total = confusion_matrix(all_y_trues, all_y_preds, labels=class_labels)
cm_normalized = confusion_matrix(all_y_trues, all_y_preds, labels=class_labels, normalize="true")

plt.figure(figsize=(7, 5))
sns.heatmap(cm_total, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel("Predicted AOI")
plt.ylabel("Actual AOI")
plt.title("Model B (Task Relevance) - LOSO Confusion Matrix")
plt.tight_layout()
plt.savefig(PROJECT_ROOT / "Stage6" / "ModelB" / "LOSO_Confusion_Matrix_ModelB.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(7, 5))
sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel("Predicted AOI")
plt.ylabel("Actual AOI")
plt.title("ModelB (Task Relevance) - Normalized LOSO Confusion Matrix")
plt.tight_layout()
plt.savefig(PROJECT_ROOT / "Stage6" / "ModelB" / "LOSO_Normalized_Confusion_Matrix_ModelB.png", dpi=300, bbox_inches="tight")
plt.show()

#Accuracy and f1-plots
x = np.arange(len(participant_ids))
width = 0.3
fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(x - width / 2, scores, width, label="Accuracy", color="steelblue")
ax.bar(x + width / 2, f1_macro_scores, width, label="Macro-F1", color="darkorange")
ax.set_xlabel("Participant")
ax.set_ylabel("Score")
ax.set_title("ModelB (Task Relevance) - LOSO Performance per Participant")
ax.set_xticks(x)
ax.set_xticklabels(participant_ids)
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig(PROJECT_ROOT / "Stage6" / "ModelB" / "LOSO_Performance_ModelB.png", dpi=300, bbox_inches="tight")
plt.show()

# LOSO above was only for evaluating generalization to unseen participants.
# For the actual deployed/live model, refit on the FULL dataset (all participants).
final_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    )
)
final_pipeline.fit(X, y)

rf = final_pipeline.named_steps["randomforestclassifier"]

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": np.mean(feature_importances, axis=0)
}).sort_values(by="importance", ascending=False)

print("\nMean feature importance across LOSO folds:")
print(importance)

# Save the FULL pipeline (imputer + model), not just the bare classifier —
# your live script will need to apply the same median-imputation at inference time.
joblib.dump(final_pipeline, PROJECT_ROOT / "Stage6" / "ModelB" / "random_forest_model_b.joblib")

# Overall generalization performance: mean tells us how well the model does on average across unseen participants;
# std tells us how consistent that is a high std means it does great on some people and poorly on others, worth investigating further.
print(f"\nMean LOSO accuracy: {np.mean(scores):.3f}")
print(f"Std LOSO accuracy: {np.std(scores):.3f}")
print(f"\nMean LOSO Macro-F1: {np.mean(f1_macro_scores):.3f}")
print(f"Std LOSO Macro-F1: {np.std(f1_macro_scores):.3f}")
print(f"Mean Dummy Accuracy: {np.mean(dummy_scores):.3f}")
print(f"Mean Dummy Macro-F1: {np.mean(dummy_f1_scores):.3f}")
if roc_auc_scores:
    print(f"\nMean LOSO ROC-AUC: {np.mean(roc_auc_scores):.3f}")
    print(f"Std LOSO ROC-AUC: {np.std(roc_auc_scores):.3f}")
else:
    print("\nROC-AUC could not be calculated for any fold.")

# Compare Random Forest and DummyClassifier
metrics = ["Accuracy", "Macro-F1"]
rf_results = [np.mean(scores), np.mean(f1_macro_scores)]
dummy_results = [np.mean(dummy_scores), np.mean(dummy_f1_scores)]
x = np.arange(len(metrics))
width = 0.35
fig, ax = plt.subplots(figsize=(8, 6))
bars_rf = ax.bar(x - width / 2, rf_results, width, label="Random Forest", color="steelblue")
bars_dummy = ax.bar(x + width / 2, dummy_results, width, label="DummyClassifier", color="darkorange")
ax.bar_label(bars_rf, fmt="%.3f", padding=3)
ax.bar_label(bars_dummy, fmt="%.3f", padding=3)
ax.set_xlabel("Evaluation Metric")
ax.set_ylabel("Score")
ax.set_title("ModelB (Task Relevance) - Random Forest vs DummyClassifier - LOSO Evaluation")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
output_path = PROJECT_ROOT / "Stage6" / "ModelB" / "RF_vs_Dummy_ModelB.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()