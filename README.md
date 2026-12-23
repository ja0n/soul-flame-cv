# Soul Flame CV
An image filter using OpenCV for image processing and pygame for drawing effects

[Check an output sample](./sample_output.mp4)

## Setup

### Init a Python environment (optional)
```
python3 -m venv .venv
.venv/bin/activate
```

### Install Depedencies
```
pip install -r requirements.txt
```

## Usage:
Run from command line passing a file path or leave empty for fetching frames from camera (webcam) feed
```
python soul_flame.py <video_file_path>
```

## Web version

A browser port lives in `web/` (plain ES modules, no framework and no build step; the
MediaPipe models and wasm are loaded from the CDN at runtime). Serve the folder, open
http://localhost:8000, then click "Start webcam", "Load sample video" or pick a local video (videos loop):

    python3 -m http.server -d web 8000

Face and hand detection each run in a Web Worker. "Holistic model" swaps them for the slower single
Holistic model.

Snap your fingers to light the flame on that hand, or put it out if that hand already has it. "Snap passes
the flame to the other hand" makes any snap switch hands instead.

"Sync picture to tracking" draws each frame with its own landmarks. Untick it for smoother video with
effects that trail behind.

Logic tests (particles, hand switching, mouth threshold): `node --test web/flame.test.js`
