# Soul Flame CV
An image filter using OpenCV for image processing and pygame for drawing effects

## Setup

### Init a Python environment (optional)
```
python3 -m venv .venv
.venv/bin/activate
```

### Install Depedencies
```
pip install -r python/requirements.txt
```

## Usage:
The Python version lives in `python/`. Run from command line passing a file path or leave empty for fetching frames from camera (webcam) feed
```
python python/soul_flame.py <video_file_path>
```

## Web version

The browser port sits at the root, so GitHub Pages can serve it as is (plain ES modules, no framework and no
build step; the MediaPipe models and wasm are loaded from the CDN at runtime). To run it locally, serve the
folder, open http://localhost:8000, then click "Start webcam", "Load sample video" or pick a local video (videos
loop):

    python3 -m http.server 8000 --bind 127.0.0.1

The sample video is cut from [American Sign Language demo - Travis
Dougherty](https://commons.wikimedia.org/wiki/File:American_Sign_Language_demo_-_Travis_Dougherty.ogv) by
Fuzheado, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/): trimmed, cropped and without sound.
The cut is under the same licence.

Face and hand detection each run in a Web Worker. The face model loses a face turned more than about 60
degrees, so a third worker with a pose model carries the last known face from there.

Snap your fingers to pass the flame to the other hand. With "snap passes the flame" off, a snap lights the
flame on that hand, or puts it out if that hand already has it.

`soul-flame.js` holds the effect without the page around it, so you can use it in your own page. Copy it with
`flame.js`, `params.js` and `detect.worker.js`, then give it a canvas and a video:

```js
import { createSoulFlame } from './soul-flame.js';

const effect = createSoulFlame({ canvas, video });
await video.play();
effect.start('my video');
```

It also takes `params` (the settings in `params.js`, read live) and `onStatus(text, isError)`. Call
`effect.reset()` before changing the video.

The panel on the right tunes the effect while it runs: particle size, speed, variation, lifetime, count and
opacity for eyes, mouth and hands, plus colours, the glide between hands and snap detection. Its View folder
has the mirror image setting (on by default), the slower Holistic model, and "sync picture to tracking", which
keeps effects from trailing behind at the cost of less smooth video. Values are saved in the browser. Press H
to hide the panel.

Particles have depth: a turned head hides the eye and mouth flames behind it, and the hand's flames wrap
around its fingers. Hands also pass in front of or behind the face, judged by how big each looks. "Show head
and hands" in the Depth folder draws the shapes used for that.

The burning hand glows from within. The Hand effect folder switches to a hand made of fire, burning edges or a
clean cut, and "hand edge blur" in the Depth folder softens its outline. The flame takes longer to reach a hand
that is further away.

Logic tests (particles, hand switching, mouth threshold): `node --test flame.test.js`
