# PEAK-poses
PEAK Poses (name WIP)-- a mod for peak that recognises gestures performed irl and triggers corresponding emotes in the game PEAK

## Detector Stuff
- `hand_landmarker.task` model downloaded from [Google Hand Landmarker page](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
- Run live hand detector stream by navigating to `/gesture_detector/` and running `python gesture_stream.py`
    - Make sure to create a venv `python -m venv .venv` and then `pip install -r requirements.txt`