import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from Processing.DataSplit import load_all_labeled, get_folds #Loads the file DataSplit.py
from sklearn.metrics import roc_auc_score
import joblib
from sklearn.dummy import DummyClassifier

# Load all participant data from the preprocessing directory
df = load_all_labeled()

# Replace with the final Stage 5 feature set.
feature_columns = [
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
LABEL_COL = "dominant_aoi"
df = df[df["dominant_aoi"].isin(["Robot", "TV", "none"])].copy()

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
dummy_scores = []
dummy_f1_scores = []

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

# Loop over every fold (every participant held out in turn),
# train fresh on everyone else, and evaluate purely on the one held-out participant.
for train_idx, test_idx in folds:
    dummy = DummyClassifier(strategy="most_frequent")
    participant = df.iloc[test_idx]["participant_id"].iloc[0]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    dummy.fit(X_train, y_train)

    dummy_pred = dummy.predict(X_test)
    dummy_scores.append(dummy.score(X_test, y_test))
    dummy_f1_scores.append(f1_score(y_test, dummy_pred, average="macro", labels=["Robot", "TV", "none"], zero_division=0))
    rf_pipeline.fit(X_train, y_train)

    rf = rf_pipeline.named_steps["randomforestclassifier"]

    feature_importances.append(
        rf.feature_importances_
    )
    print(f"\n===== Participant {participant} =====")

    y_pred = rf_pipeline.predict(X_test)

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
            average="macro",
            zero_division=0
        )
    )
    print(f"Fold Macro-F1: {f1_macro_scores[-1]:.3f}")
# Pull the actual RandomForestClassifier back out of the pipeline so we can inspect its feature importances.
# Because rf_pipeline is trained again for each LOSO fold,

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
joblib.dump(final_pipeline, "random_forest_model.joblib")

# Overall generalization performance: mean tells us how well the model does on average across unseen participants;
# std tells us how consistent that is a high std means it does great on some people and poorly on others, worth investigating further.
print(f"\nMean LOSO accuracy: {np.mean(scores):.3f}")
print(f"Std LOSO accuracy: {np.std(scores):.3f}")
print(f"\nMean LOSO Macro-F1: {np.mean(f1_macro_scores):.3f}")
print(f"Std LOSO Macro-F1: {np.std(f1_macro_scores):.3f}")
if roc_auc_scores:
    print(f"\nMean LOSO ROC-AUC: {np.mean(roc_auc_scores):.3f}")
    print(f"Std LOSO ROC-AUC: {np.std(roc_auc_scores):.3f}")
else:
    print("\nROC-AUC could not be calculated for any fold.")
print(f"Mean Dummy Accuracy: {np.mean(dummy_scores):.3f}")
print(f"Mean Dummy Macro-F1: {np.mean(dummy_f1_scores):.3f}")
