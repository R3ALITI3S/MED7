import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from Processing.DataSplit import load_all_labeled, get_folds #Loads the file DataSplit.py


# Replace with the final Stage 5 feature set.
feature_columns = [
    # AOI Can be changed to what we pick as attention labels
    # How much time and what proportion of the
    # window was spent looking at the robot.
    "robot_dwell_time",
    "robot_dwell_ratio",
    "robot_fixation_count",

    # Oculomotor eye-movement dynamics within the window.
    "mean_fixation_duration",
    "saccade_count",
    "mean_saccade_velocity",
    "max_saccade_velocity",
    "fixation_dispersion",  # how spread out gaze points were during fixations

    # Pupil diameter statistics within the window.
    "mean_pupil_size",
    "std_pupil_size",
    "pupil_slope",  # whether pupil size was trending up/down over the window
]

WINDOW_SECONDS = 2.0  # length of each aggregation window
LABEL_COL = "attention_label"

# Build the feature matrix (X), the target labels (y), and the participant ID for each row (groups)
# groups is what lets us split by participant rather than randomly, further down.
X = df[feature_columns].to_numpy()
y = df[LABEL_COL].to_numpy()
groups = df["Participant"].to_numpy()

# get_folds() returns a list of (train_indices, test_indices) pairs one pair per held-out participant, using Leave-One-Subject-Out (LOSO).
# Each fold trains on every participant except one, then tests on that one, simulating how the model would perform on someone it has never seen
folds = get_folds(df, group_col="Participant", method="loso")

scores = []  # will hold one accuracy score per held-out participant
f1_scores = []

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

# Loop over every fold (every participant held out in turn),
# train fresh on everyone else, and evaluate purely on the one held-out participant.
for train_idx, test_idx in folds:
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    rf_pipeline.fit(X_train, y_train)

    y_pred = rf_pipeline.predict(X_test)

    # Precision/recall/F1 per class,
    # so we can see if the model is weaker on one attention category (e.g. "neither") than the others.
    print(classification_report(y_test, y_pred))

    score = rf_pipeline.score(X_test, y_test)
    scores.append(score)

    print(f"Held-out participant fold accuracy: {score:.3f}")

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:")
    print(cm)

    f1_scores.append(
        f1_score(
            y_test,
            y_pred,
            average="weighted"
        )
    )

    print(f"Fold weighted F1: {f1_scores[-1]:.3f}")

# Pull the actual RandomForestClassifier back out of the pipeline so we can inspect its feature importances.
# Because rf_pipeline is trained again for each LOSO fold,
# the feature importances below correspond only to the
# final fold processed in the loop.
rf = rf_pipeline.named_steps["randomforestclassifier"]

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": rf.feature_importances_
}).sort_values(
    by="importance",
    ascending=False
)

print("\nFeature importance:")
print(importance)

# Overall generalization performance: mean tells us how well the model does on average across unseen participants;
# std tells us how consistent that is a high std means it does great on some people and poorly on others, worth investigating further.
print(f"\nMean LOSO accuracy: {np.mean(scores):.3f}")
print(f"Std LOSO accuracy: {np.std(scores):.3f}")
print(f"\nMean LOSO weighted F1: {np.mean(f1_scores):.3f}")
print(f"Std LOSO weighted F1: {np.std(f1_scores):.3f}")