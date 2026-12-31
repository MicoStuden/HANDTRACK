# HANDTRACK

A Python prototype for real-time hand tracking and virtual reticle control using a standard webcam.

**Status:** Functional software prototype (V1), under active development. Hardware integration is planned for V2 and is not implemented yet.

## Demo

[Watch HANDTRACK in action](demo.mp4)


## Features

- Detects and tracks one hand using MediaPipe's 21 hand landmarks.
- Estimates the palm centre from a polygon formed by six selected landmarks.
- Applies independent One Euro Filters to the horizontal and vertical coordinates to reduce jitter.
- Moves a virtual reticle towards the filtered palm centre using proportional control with a two-pixel dead zone.
- Displays the hand skeleton, raw and filtered centroids, reticle position and tracking error.
- Keeps the reticle visible when the hand leaves the frame.

## How it works

```text
Webcam frame
    |
    v
OpenCV (BGR to RGB)
    |
    v
MediaPipe Hand Landmarker (21 landmarks)
    |
    v
Palm polygon / centroid estimation
    |
    v
One Euro Filter (X and Y)
    |
    v
Proportional controller
    |
    v
Virtual reticle and tracking diagnostics
```

The prototype uses image moments to estimate the palm centroid. A One Euro Filter smooths each coordinate before the proportional controller updates the reticle position. The reticle moves according to the current positional error, with a dead zone to avoid unnecessary movement near the target.

## Setup

Tested on Windows 11 with Python 3.14.7 and a standard webcam. Dependency versions are recorded in `requirements.txt`. Other operating systems and Python versions have not been tested.

Download or clone this repository and open a terminal in its root directory.

### 1. Create a virtual environment and install dependencies

On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Download the model

Download the official [MediaPipe Hand Landmarker model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task).

Save it as `hand_landmarker.task` in the same directory as `hand_tracking.py`. The third-party model is not included in this repository.

### 3. Run HANDTRACK

```powershell
.\.venv\Scripts\python.exe hand_tracking.py
```

Press **Q** in the webcam window to exit.

## Visual indicators

| Indicator | Meaning |
| --- | --- |
| Blue hand skeleton and green points | Hand connections and landmarks |
| Yellow outline | Palm polygon |
| Blue dot | Raw palm centroid |
| Red dot | Filtered palm centroid |
| Orange dot | Virtual reticle |

## Project structure

```text
HANDTRACK/
├── hand_tracking.py       # Main hand tracking prototype
├── webcam.py              # Standalone webcam test
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md
```

Download the separately required `hand_landmarker.task` model into the project root.

## Roadmap

- [x] V1: Webcam capture, hand landmark detection and palm tracking
- [x] V1: Adaptive filtering and virtual reticle control
- [ ] V1: Further code organisation, tracking evaluation and parameter tuning
- [ ] V2: Electromechanical hardware integration and testing

## Acknowledgements

This project uses [MediaPipe](https://github.com/google-ai-edge/mediapipe), [OpenCV](https://opencv.org/), NumPy and the OneEuroFilter Python package. The pretrained Hand Landmarker model is provided by Google MediaPipe.

---

Developed by Mico Studen, Computer Engineering student at the University of Padua.
