import { HEIGHT, WIDTH } from './flame.js';
import { createPanel, loadParams } from './panel.js';
import { createSoulFlame } from './soul-flame.js';

const glCanvas = document.getElementById('gl');
const video = document.getElementById('video');
const statusEl = document.getElementById('status');
const startBtn = document.getElementById('start');
const fileInput = document.getElementById('file');
const sampleBtn = document.getElementById('sample');
const fullscreenBtn = document.getElementById('fullscreen');

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
  statusEl.setAttribute('role', isError ? 'alert' : 'status');
}

const params = loadParams();
let effect = null;
let objectUrl = null;

function detachVideo() {
  effect.reset();
  if (video.srcObject) {
    for (const t of video.srcObject.getTracks()) t.stop();
    video.srcObject = null;
  }
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  video.removeAttribute('src');
  video.load();
}

startBtn.addEventListener('click', async () => {
  try {
    setStatus('Requesting webcam…');
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: WIDTH }, height: { ideal: HEIGHT } },
      audio: false,
    });
    detachVideo();
    video.loop = false;
    video.srcObject = stream;
    await video.play();
    effect.start('webcam');
  } catch (e) {
    setStatus(`Webcam error: ${e.message}`, true);
  }
});

async function playVideo(src, name) {
  try {
    setStatus(`Opening ${name}…`);
    detachVideo();
    video.loop = true;
    if (src instanceof Blob) src = objectUrl = URL.createObjectURL(src);
    video.src = src;
    await video.play();
    effect.start(`"${name}", looping`);
  } catch (e) {
    setStatus(`Video error: ${e.message}`, true);
  }
}

fileInput.addEventListener('change', () => {
  const file = fileInput.files && fileInput.files[0];
  if (file) playVideo(file, file.name);
});

sampleBtn.addEventListener('click', () => {
  playVideo('./sampleVideo.webm', 'sampleVideo.webm');
});

fullscreenBtn.addEventListener('click', async () => {
  try {
    await glCanvas.requestFullscreen();
    effect?.reportStatus();
  } catch (e) {
    setStatus(`Fullscreen error: ${e.message}`, true);
  }
});

video.addEventListener('error', () => {
  if (video.error) setStatus(`Video error: ${video.error.message || video.error.code}`, true);
});

video.muted = true;
try {
  effect = createSoulFlame({ canvas: glCanvas, video, params, onStatus: setStatus });
} catch (e) {
  setStatus(`Renderer error: ${e.message}`, true);
  for (const control of [startBtn, fileInput, sampleBtn]) control.disabled = true;
}

const applyMirror = () => glCanvas.classList.toggle('mirrored', params.view.mirror);
applyMirror();
createPanel(params, (key) => (key === 'mirror' ? applyMirror() : effect?.updateView(key))).catch((e) => {
  setStatus(`Settings panel unavailable: ${e.message}`, true);
});
