# MED7: Gaze, AOI, and Attention Classification
MED7 is an end-to-end research project that turns Tobii Glasses 3 recordings into
attention-classification datasets and models. The pipeline combines:
- Raw and processed gaze/pupil measurements
- Blink, fixation, and saccade detection
- Tobii scene-video recordings
- YOLO object detections
- Gaze-to-AOI mapping
- Sliding-window feature engineering
- Random Forest models for visual-attention prediction
The project is organized as six stages. Stage 1 and Stage 2 prepare gaze data,
Stages 3-5 create and analyze features, and Stage 6 trains/evaluates the final
models.

<img width="8192" height="1001" alt="Tobii Gaze Feature Pipeline-2026-12-17-105928" src="https://github.com/user-attachments/assets/7c613a97-7806-4e4f-b190-cfab5f4d61b0" />

## Project objective
The project answers two related questions:
- **Model A - visual attention target:** Given one 5-second window, does the
  participant's dominant gaze belong to `Robot`, `TV`, or `none`?
- **Model B - task relevance:** Given one window and the current task phase,
  is the participant looking at the task-relevant AOI (`Relevant`) or not
  (`Irrelevant`)?
Model A is a three-class problem. Model B is a binary problem created from the
task mapping and the dominant gaze AOI in each window.
## Data inventory
### Participants
The repository contains raw gaze data for Participants 1-13. Their coverage is
not identical:
| Participant | Raw gaze | Processed CSV | Stage 2 output | Stage 3/feature output |
|---|---|---|---|---|
| 1-6 | Yes | Yes | Yes | Yes |
| 7 | Yes | No | No | Partial AOI/window work only |
| 8 | Yes | No | No | Partial AOI/window work only |
| 9 | Yes | Yes | Yes | Yes |
| 10-12 | Yes | Yes | Yes | Yes |
| 13 | Yes | Yes | No | Stage 3 and Stage 5 files exist; Stage 2 input is missing |
Participants 7 and 8 are represented in `Results/`, mainly for the separate
YOLO/AOI experiments. Participants 1-6 and 9-12 are the core processed
participant set. Participant 13 is present in the Stage 3 and Stage 5 artifacts,
but the Stage 2 preprocessed file and missing-value analysis treat it specially.
### Dataset directories
| Dataset location | Role |
|---|---|
| `RawData/GazeData/Participant_*_GZ` | Original Tobii Glasses 3 gaze recordings. The files store JSON lines and may be plain text or gzip-compressed. |
| `ProcessedData/Participant_*_GZ.csv` | Converted, flattened gaze tables with pupil, validity, gaze, origin, direction, and 3D gaze columns. |
| `Stage2-data/Participant_*_GZ_preprocessed.csv` | Stage 2 gaze tables with blink flags, smoothed gaze, angles, velocity, event labels, and corrected pupil values. |
| `Stage 3/AOI/Participant_*_AOI.csv` | Per-sample AOI data produced from the YOLO/gaze path. |
| `Stage 3/Windows/Participant_*_Windows.csv` | 5-second windows with 50% overlap: `start_time`, `end_time`, gaze validity, AOI ratios, dwell, and confidence features. |
| `Stage 3/Stage3Data/Participant_*_GZ_AOI.csv` | Sample-level gaze data merged with YOLO AOI labels. |
| `Stage5/NewStage5Data/Participant_*_Features.csv` | Final Stage 5 feature table: window metadata plus fixation, saccade, blink, pupil, AOI, and transition features. |
| `Stage5/FeatureDrop/` | Alternative Stage 3 data after selected low-value columns are removed. |
| `Stage5/Stage5Data/` | Alternative Stage 5 data location. |
| `Results/Dataset/Participant_{7,8}.csv` | Window-level experimental datasets for Participants 7 and 8. |
`Stage 3/Windows/` contains 526-688 windows per available participant. The
`NewStage5Data` files preserve the same window counts and add the handcrafted
window features.
## End-to-end data flow
```text
Tobii Glasses 3 raw JSON/gzip
        |
        | Processing/load_data.py
        v
ProcessedData/Participant_*_GZ.csv
        |
        | Stage2/Stage-2.py
        v
Stage2-data/Participant_*_GZ_preprocessed.csv
        |
        +-------------------------------+
        |                               |
        v                               v
Recorded scene video            Preprocessed gaze samples
        |                               |
        v                               |
YOLO detector                     Stage 3 mapping
        |                               |
        +---------- synchronize --------+
        v
Stage 3/AOI/Participant_*_AOI.csv
        |
        | Stage 3/YOLOOfline.py
        v
Stage 3/Windows/Participant_*_Windows.csv
and
Stage 3/Stage3Data/Participant_*_GZ_AOI.csv
        |
        | Stage5/FeatureCount_updated.py
        v
Stage5/NewStage5Data/Participant_*_Features.csv
        |
        | Processing/DataSplit.py
        | participant-aware loading and LOSO folds
        v
Stage6/ModelA/RandomForest.py
Stage6/ModelB/ModelB.py
        |
        v
Random Forest .joblib pipeline and evaluation plots
```
The key rule is participant-aware evaluation: windows from the same participant
must remain together. The model stage uses Leave-One-Subject-Out (LOSO)
cross-validation, training on all except one held-out participant and testing
only on that participant.
## Stage 1: Data acquisition and CSV conversion
Stage 1 obtains and converts the gaze recordings.
- `ConnectionToTheGlasses.py`
  - Connects to Tobii Glasses 3 at `192.168.75.51`.
  - Starts the scene-camera and gaze streams.
  - Displays a live scene view with the latest gaze point.
- `Processing/load_data.py`
  - Finds JSON-line gaze files under `RawData/GazeData/`.
  - Accepts plain text or gzip-compressed files.
  - Flattens nested gaze dictionaries into tabular columns.
  - Splits `gaze2d` into `gaze2d_x` and `gaze2d_y`.
  - Creates per-eye validity flags and an overall gaze-validity flag.
  - Assigns task names from timestamp ranges.
  - Writes `ProcessedData/Participant_<ID>_GZ.csv`.
- `DatasetPreprocessing.py`
  - A separate placeholder/template loader for a future generic `DATASET`
    folder and 70/15/15 train/validation/test split.
  - It is not the active MED7 Stage 1 loader until its TODO column names and
    target column are replaced.
Supporting Stage 1 utilities include `Processing/DataFix.py`,
`Processing/Loading_IMUData.py`, `Processing/Equations.py`, and
`Processing/saccade_detection.py`. These cover column repair, IMU processing,
derived calculations, and saccade work for experimental or alternate data paths.
## Stage 2: Gaze and pupil preprocessing
`Stage2/Stage-2.py` processes each file in `ProcessedData/` independently.
It performs:
1. Required-column and timestamp validation.
2. Sorting and removal of duplicate timestamps.
3. Blink candidate detection where both pupil values are missing.
4. Blink-duration filtering between 30 ms and 3 seconds.
5. Short-gap interpolation for 2D gaze coordinates.
6. Median smoothing of gaze position.
7. Conversion of normalized gaze coordinates to horizontal/vertical angles.
8. Angular gaze-velocity calculation.
9. I-VT event classification using a 30 deg/s threshold:
   - `fixation`
   - `saccade`
   - `blink`
   - `unclassified`
10. Pupil averaging, blink removal, interpolation, baseline correction,
    relative pupil calculation, and gaze drift correction.
The Stage 2 outputs are written to `Stage2-data/` and blink-detection plots to
`Plots/`. The code currently defines only a partial set of recording switches;
this is why the complete Stage 2 participant set is smaller than the raw-data set.
## Stage 3: YOLO object detection and AOI mapping
The main Stage 3 implementation is `Stage 3/YOLOOfline.py`. An alternate
experiment is in `Stage3-4/Stage3.4.py`.
The Stage 3 flow is:
1. Load a preprocessed gaze table and/or previously generated AOI CSV.
2. Open the participant scene video.
3. Load a YOLO detector from `runs/detect/train/weights/best.pt`.
4. Run YOLO detection on each frame.
5. Map each normalized gaze point to the highest-confidence detected bounding
   box containing that point.
6. Assign `Robot`, `TV`, `none`, `invalid`, or `unmatched`.
7. Synchronize gaze samples with scene-video frame timestamps.
8. Split synchronized samples into 5-second windows.
9. Move the window in 2.5-second steps (50% overlap).
10. Require at least 50% usable gaze samples before reporting AOI ratios.
11. Calculate Robot/TV dwell durations and gaze-associated YOLO confidence
    statistics.
The window configuration is centralized in `YOLOOfline.py`:
| Setting | Value |
|---|---:|
| Window size | 5.0 s |
| Window overlap | 50% |
| Window step | 2.5 s |
| Minimum valid gaze ratio | 50% |
| Gaze/video synchronization offset | 0 s |
Representative window fields include:
- `participant_id`, `window_id`, `start_time`, `end_time`
- `total_samples`, `valid_samples`, `valid_ratio`
- `robot_ratio`, `tv_ratio`, `none_ratio`, `dominant_aoi`
- Robot/TV dwell durations and mean dwell
- Mean, median, minimum, and maximum gaze-associated YOLO confidence
Stage 3 generated 11 core participant datasets: Participants 1-6 and 9-13.
The `YOLO/` folder contains the separate real-time/training utilities,
weight files, and dataset preparation scripts.
## Stage 4: Sliding-window and task integration
Stage 4 is functionally integrated with Stage 3 in this branch:
- `Stage 3/Windows/` stores the complete 5-second window tables.
- `Stage 3/Stage3Data/` stores sample-level gaze plus AOI labels.
- `Stage3-4/Stage3.4.py` provides an alternate YOLO and window-processing
  implementation.
This stage joins:
```text
gaze sample + event + pupil state
        +
frame-synchronized AOI/detection
        +
window/task metadata
```
The result is the material that Stage 5 reduces into a compact machine-learning
feature table.
## Stage 5: Feature extraction and analysis
`Stage5/FeatureCount_updated.py` joins each `Stage 3/Windows/` CSV with the
corresponding `Stage 3/Stage3Data/` CSV and extracts the features for every
window.
Extracted feature groups include:
- **Fixations:** count, total duration, mean duration, and dispersion
- **Saccades:** count, rate, velocity, and amplitude
- **Blinks:** count and rate
- **Pupil:** mean, standard deviation, maximum dilation, and slope
- **AOI/dwell:** Robot/TV dwell and visit counts
- **Transitions:** AOI transitions, transition entropy, Robot return count/rate
- **Context:** dominant AOI and task label inherited from the window/sample data
Feature extraction outputs are saved as:
```text
Stage5/NewStage5Data/Participant_<ID>_Features.csv
```
Additional Stage 5 scripts:
- `NormData.py` fills numeric missing values with medians, applies Yeo-Johnson
  power transformation, standardizes features, and writes
  `Stage5/Stage5Data/`.
- `DropFeatures.py` removes configured columns and writes
  `Stage5/FeatureDrop/`.
- `MissingValues.py` analyzes missing feature values and excludes Participant 13
  in this analysis, while writing `Stage5/Plots/Missing_Values.csv`.
- `SaccadeAnalysis.py` validates saccade event groups and exports saccade
  summaries.
- `Histograms_Updated.py` plots all numeric feature distributions.
- `OrginalsScript/` contains earlier versions of feature-counting and histogram
  scripts.
The repository includes a known participant-coverage caveat: Participant 13
appears in Stage 3 and Stage 5 artifacts, but the Stage 2 input is absent and
some Stage 5 diagnostics exclude Participant 13.
## Stage 6: Attention models
### Model A: visual attention target
`Stage6/ModelA/RandomForest.py` trains a Random Forest to classify:
```text
dominant_aoi -> Robot | TV | none
```
Model A uses fixation, saccade, blink, and pupil features. It evaluates with
LOSO and also refits one full pipeline on all available participants for later
use.
### Model B: task relevance
`Stage6/ModelB/ModelB.py` derives a binary task-relevance label:
| Task | Expected AOI |
|---|---|
| Introduction | No relevant AOI; excluded |
| Explain Topic 1 | Robot |
| Explain Topic 2 | Robot |
| Correct in Neo4J | TV |
| Correct in Neo4J again | TV |
Model B compares `dominant_aoi` with `expected_aoi`:
- `Relevant`: dominant AOI matches the task's expected AOI
- `Irrelevant`: dominant AOI does not match it
Model B includes the AOI ratios and dwell features in addition to the fixation,
saccade, blink, and pupil features.
### Common model pipeline
Both models use:
1. Median imputation for missing feature values.
2. `RandomForestClassifier` with 200 trees and `max_depth=10`.
3. Balanced class weights.
4. Random seed `42`.
5. LOSO cross-validation.
6. A DummyClassifier baseline using the most frequent class.
7. Accuracy, macro-F1, ROC-AUC where possible, confusion matrices, and feature
   importance reporting.
Each script first evaluates participant generalization and then fits a final
pipeline on the complete loaded feature table. The deployed artifact is a full
scikit-learn pipeline, not only a bare forest:
```text
Stage6/ModelA/random_forest_model_a.joblib
Stage6/ModelB/random_forest_model_b.joblib
```
Evaluation plots are stored beside each model script.
## YOLO and supporting files
The `YOLO/` directory is responsible for the object-detection side of the project:
- `YOLO-Implementation.py`: trains a YOLO model on `YOLO/dataset/data.yaml`.
- `Predict.py`, `Track.py`, `LoadTrainedModel.py`: inference/tracking utilities.
- `YOLOForGlasses.py`: live Glasses 3 scene feed combined with YOLO segmentation.
- `Datapros/`: video-to-frame conversion and dataset label/split utilities.
- `yolo26n.pt`, `yolo26n-seg.pt`: pretrained YOLO weights.
- `runs/detect/train/weights/best.pt`: trained detector expected by the Stage 3
  offline script.
The repository also contains:
```text
Plots/                  Stage 2 blink plots
Results/AOI/            Participant 7 and 8 AOI data
Results/Dataset/        Participant 7 and 8 window datasets
Stage5/Plots/           Missing-value, saccade, and histogram plots
runs/detect/train/      YOLO training artifacts
```
## Repository structure
```text
MED7/
├── RawData/
│   └── GazeData/                 Participant raw gaze recordings
├── Processing/
│   ├── load_data.py              Raw JSON -> processed CSV
│   ├── DataFix.py                Column repair utility
│   ├── Loading_IMUData.py        IMU extraction
│   ├── Equations.py              Derived calculations
│   ├── DataSplit.py              Participant-aware splits and LOSO
│   └── saccade_detection.py      Saccade utility
├── ProcessedData/                Participant raw-to-tabular gaze CSVs
├── Stage2/
│   └── Stage-2.py                Gaze/pupil preprocessing
├── Stage2-data/                  Preprocessed gaze CSVs
├── Stage 3/
│   ├── YOLOOfline.py             Offline YOLO/AOI/window pipeline
│   ├── AOI/                      Per-sample AOI files
│   ├── Windows/                  5-second window files
│   └── Stage3Data/               Merged gaze/AOI sample files
├── Stage3-4/
│   └── Stage3.4.py               Alternate Stage 3/4 pipeline
├── Stage5/
│   ├── FeatureCount_updated.py   Handcrafted window features
│   ├── NormData.py               Transformation and scaling
│   ├── DropFeatures.py           Low-value-column removal
│   ├── MissingValues.py          Missing-data analysis
│   ├── SaccadeAnalysis.py        Saccade event analysis
│   ├── Histograms_Updated.py     Feature distributions
│   ├── NewStage5Data/            Final feature CSVs
│   ├── FeatureDrop/              Feature-removed alternative data
│   ├── Stage5Data/               Normalized alternative data
│   └── Plots/                    Analysis plots
├── Stage6/
│   ├── ModelA/
│   │   └── RandomForest.py       Dominant-AOI classifier
│   └── ModelB/
│       └── ModelB.py             Task-relevance classifier
├── YOLO/
│   ├── Datapros/                 Label/frame/split preparation
│   ├── YOLO-Implementation.py    YOLO training
│   ├── YOLOForGlasses.py         Live Glasses + YOLO
│   └── weights/models            Detector and segmentation weights
├── Results/                      Participant 7/8 experimental outputs
├── Plots/                        Stage 2 output plots
├── ConnectionToTheGlasses.py     Live Glasses 3 connection
├── DatasetPreprocessing.py       Generic placeholder loader/splitter
└── README.md
```
## Dependencies
The scripts require Python plus a selection of the following packages:
```text
pandas
numpy
matplotlib
seaborn
scikit-learn
opencv-python
torch
ultralytics
joblib
g3pylib
```
This branch include a pinned `requirements.txt` for the requirements
## Running the pipeline
Run scripts from the repository root. Several scripts use paths relative to
`Path(__file__)`, but others contain Windows-style relative paths or fixed
participant values. Review the top configuration block before running a script.
The normal order is:
```bash
python Processing/load_data.py
python Stage2/Stage-2.py
python "Stage 3/YOLOOfline.py"
python Stage5/FeatureCount_updated.py
python Processing/DataSplit.py
python Stage6/ModelA/RandomForest.py
python Stage6/ModelB/ModelB.py
```
Stage 3 can reuse cached AOI data by setting `RUN_YOLO = False` and retaining
the expected `Stage 3/Stage3Data/` or `Stage 3/AOI/` files. Otherwise it expects
the participant scene video, trained YOLO weights, and gaze recording.
## Important configuration points
- `Processing/load_data.py`: set `P`, `TASK_SWITCHES`, and `TASK_NAMES` for the
  target participant and session.
- `Stage2/Stage-2.py`: update input/output paths if the repository is not run
  from its expected working location.
- `Stage 3/YOLOOfline.py`: set `PARTICIPANT`, `RUN_YOLO`, model path, video
  path, GAZE offset, and device configuration.
- `Stage5/FeatureCount_updated.py`: uses a 0-second gaze offset and must remain
  consistent with the offset used in `YOLOOfline.py`.
- `Processing/DataSplit.py`: current loading matches files ending in
  `_Features.csv`; LOSO uses the `participant_id`/`Participant` group column.
- `Stage6/ModelA/RandomForest.py` and `Stage6/ModelB/ModelB.py`: update
  `feature_columns` and label logic when the Stage 5 schema changes.
## Data-flow invariants
The scripts are reliable only while these relationships remain consistent:
- Participant ID is preserved across every stage.
- Window counts match between `Stage 3/Windows/` and Stage 5 feature files.
- Sample counts inside each window match `Stage 3/Stage3Data/`.
- `GAZE_OFFSET_SECONDS` is identical in Stage 3 and Stage 5.
- Window size and overlap are identical in AOI/window creation and feature
  extraction.
- Model splits never place rows from the same participant in both train and test
  data.
- The saved inference pipeline includes median imputation and receives exactly
  the same feature-column order used during training.

## Overview of the model
<p align="center">
  <img width="2002" height="8192" alt="Tobii Gaze Feature Pipeline-2026-12-17-122929" src="https://github.com/user-attachments/assets/39de5174-3bf9-4a12-85bb-55d212e3f006" />
</p>
