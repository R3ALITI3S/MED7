# MED7 package list
imports of packages

## MED7 application and scripts
Pyhton 3.10.12

| Package to install | Python import | Used for |
| --- | --- | --- |
| `g3pylib` | `g3pylib` | Tobii Pro Glasses 3 connection, gaze and video streaming. Bundled under `glasses3-pylib/`. |
| `joblib` | `joblib` | Saving/loading the attention model. |
| `numpy` | `numpy` | Numeric and gaze-data operations. |
| `pandas` | `pandas` | Tabular gaze, IMU, and model data. |
| `scikit-learn` | `sklearn` | Clustering, preprocessing, and classification. |
| `matplotlib` | `matplotlib` | Model and analysis plots. |
| `opencv-python` | `cv2` | Video/image capture and processing. |
| `torch` | `torch` | YOLO inference runtime. |
| `ultralytics` | `ultralytics` | YOLO object detection/tracking. |
| `tobii-research` | `tobii_research` | Tobii Research SDK import in `Setup.py`. |

## Bundled `g3pylib` declared runtime dependencies

These are declared by `glasses3-pylib/pyproject.toml` and
`glasses3-pylib/requirements.txt`:

| Package to install | Used for |
| `websockets` | Glasses API WebSocket communication. |
| `zeroconf` | Glasses network discovery. |
| `aiortsp` | RTSP streaming. The manifest installs it from a Git repository. |
| `av` | Audio/video stream handling. |
| `aiohttp` | Asynchronous HTTP requests for recordings. |

`g3pylib` also imports `dpkt` for RTP packet handling, although it is not
listed directly in the bundled library's runtime dependency declarations.

## Optional `g3pylib` development and examples

These packages are only needed for the bundled library's tests, development
tools, examples, or example controller; they are not all needed for the MED7
scripts:

| Package to install | Purpose |
| `flit_core` | Build backend declared by `glasses3-pylib/pyproject.toml`. |
| `python-dotenv` | Environment configuration in library examples/tests. |
| `pytest` | Library tests. |
| `pytest-dotenv` | Environment setup for library tests. |
| `pytest-asyncio` | Async library tests. |
| `pre-commit` | Library development hooks. |
| `pyflakes` | Library linting. |
| `black` | Library formatting. |
| `isort` | Library import sorting. |
| `pdoc` | Optional library documentation generation. |
| `kivy[media]` | Optional graphical glasses example application. |

