# MED7

MED7 is a research pipeline for processing eye-tracking and motion data collected with Tobii Glasses 3. The project combines gaze data preprocessing and saccade analysis with YOLO-based scene-segment detection, including a Stage 8 proof-of-concept for real-time combined gaze and object-segmentation visualization.

## Project areas

- **Glasses connection:** Connect to Tobii Glasses 3, stream scene video and gaze data, and display the gaze position in real time.
- **Data processing:** Clean participant gaze recordings, merge and split datasets, calculate eye-movement features, and detect saccades.
- **YOLO:** Prepare frames and labels, train or load a segmentation model, run predictions, and track objects in video.
- **Stage 8:** Combine live Glasses 3 video, gaze coordinates, and trained YOLO segmentation in a single OpenCV window.

## Repository layout

```text
ConnectionToTheGlasses.py       Live scene/gaze display for Tobii Glasses 3
DatasetPreprocessing.py         Example template for dataset loading and splitting
Processing/                     Gaze-data loading, cleanup, equations, and saccade detection
Stage1/                         Initial data and preprocessing work
Stage2-data/                    Preprocessed participant gaze data
Stage5/                         Data normalization and histogram analysis
Stage6/                         Random Forest experiment
Stage8/                         Real-time proof-of-concept integration
RawData/GazeData/               Participant gaze files in their original format
ProcessedData/                  Processed participant CSV files
Stage5/Stage5Data/              Normalized and processed Stage 5 data
YOLO/                           YOLO data preparation, training, inference, and tracking scripts
runs/detect/                    YOLO training and validation outputs and model weights
Plots/                          Generated blink-detection plots
```

## Requirements

The scripts are written for Python and require a desktop environment with OpenCV window support for live visualization.

Core packages used by the repository include:

- `opencv-python`
- `g3pylib`
- `ultralytics`
- `torch`
- `numpy`
- `pandas`
- `scikit-learn`
- `joblib`

Install the main runtime packages with:

```bash
python -m pip install opencv-python g3pylib ultralytics torch numpy pandas scikit-learn joblib
```

CUDA is optional. The scripts select CUDA automatically when PyTorch detects an available GPU; otherwise, they use the CPU.

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/R3ALITI3S/MED7.git
   cd MED7
   git switch Stage-8
   ```

2. Install the required Python packages listed above.

3. Connect the computer to the Tobii Glasses 3 network.

4. Set the glasses hostname/IP address in `ConnectionToTheGlasses.py` or `Stage8/RealTimeProofOfConcept.py`.

5. Confirm that the trained YOLO weights are available at:

   ```text
   runs/detect/train/weights/best.pt
   ```

## Usage

### Display live glasses video and gaze

```bash
python ConnectionToTheGlasses.py
```

Press `Q` in the OpenCV window to stop the stream.

### Run Stage 8 real-time integration

```bash
python Stage8/RealTimeProofOfConcept.py
```

This script streams the Glasses 3 scene camera and gaze data, runs YOLO segmentation on recent frames, overlays the gaze position, and reports the live YOLO FPS.

Before running this script, update `HOSTNAME` and the attention-classifier model path at the top of the file. The classifier path is currently a placeholder and must point to a valid saved model:

```python
HOSTNAME = "192.168.0.150"
reg = joblib.load("CHANGE THE NAME TO THE MODEL OUTPUT HERE")
```

Press `Q` to close the visualization.

### Run YOLO prediction or tracking

The scripts in `YOLO/` contain examples for loading a model, predicting on a source, or tracking objects:

```bash
python YOLO/Predict.py
python YOLO/Track.py
```

Update the model and source paths in these scripts before use. `YOLO/YOLOForGlasses.py` provides an integration-focused live YOLO example.

### Prepare YOLO data

Use the utility scripts in `YOLO/Datapros/`:

- `VidToFrame.py` extracts frames from video.
- `Datalabel.py` assists with label conversion or preparation.
- `DatasetSplitter.py` splits frames and annotations into dataset partitions.

### Analyze gaze data

The `Processing/` directory contains data loading and cleanup utilities. `Processing/saccade_detection.py` calculates gaze velocity and adaptive saccade thresholds, groups candidate events, and reports amplitude and acceleration values.

## Configuration

The repository contains several machine-specific values that may need updating:

- Tobii Glasses 3 IP address or hostname
- Paths to YOLO weights
- Video and image input paths
- Participant dataset paths
- Saved attention or classifier model paths
- YOLO image size and confidence threshold

Review scripts before running them, especially the Stage 8 proof-of-concept and YOLO utility scripts.

## Data

Participant data is organized into raw gaze folders, processed CSV files, and stage-specific data directories. Example recording directories use numeric participant IDs. Files should not be assumed to contain anonymized data; follow the applicable research ethics and participant consent requirements before sharing outputs.

## Training results

The repository includes YOLO training artifacts under `runs/detect/train/`, including:

- Metrics curves and confusion matrices
- Example training and validation batches
- `weights/best.pt` and `weights/last.pt`

A separate `YOLO/yolo26n.pt` and segmentation weights are also stored in the repository.

## Current limitations

- There is no consolidated dependency manifest or environment lock file.
- Several scripts contain hard-coded local paths or placeholder model names.
- Dataset preprocessing scripts may require participant-specific column definitions and file layouts.
- Stage 8 is a proof-of-concept integration and is not a production application.
- Generated research data and trained weights are stored in this repository and may require substantial local storage.

## Branch context

This README describes the `Stage-8` branch. Other branches contain earlier stages or experiments, including preprocessing, blink detection, saccade detection, clustering, random-forest and SVM experiments, and separate YOLO implementations.
