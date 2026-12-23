import {
  HEIGHT,
  LEFT_IRIS_LANDMARKS,
  RIGHT_IRIS_LANDMARKS,
  WIDTH,
  FixedStep,
  assignSides,
  HandSwitch,
  SnapDetector,
  flameAfterSnap,
  gaussianKernel,
  makeFlames,
  particleColor,
  particleSize,
  placeHand,
  PARK,
  park,
  placeIris,
  placeMouth,
} from './flame.js';
import { mergeParams } from './params.js';

const KSIZE = 21;
const SIGMA = 3.5; // What cv2.GaussianBlur derives for ksize 21 with sigma 0

const glCanvas = document.getElementById('gl');
const video = document.getElementById('video');
const statusEl = document.getElementById('status');
const startBtn = document.getElementById('start');
const fileInput = document.getElementById('file');
const sampleBtn = document.getElementById('sample');

const overlay = document.createElement('canvas');
overlay.width = WIDTH;
overlay.height = HEIGHT;
const ctx = overlay.getContext('2d');

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
  statusEl.setAttribute('role', isError ? 'alert' : 'status');
}

const params = mergeParams(null);
const sprites = new Map();

// The bright core replaces the halo instead of blending, as pygame.draw.circle does
function makeSprite(r, group) {
  const inner = particleSize(r, group);
  const outer = inner * group.haloScale;
  const size = Math.ceil(outer) * 2 + 2; // 1px margin keeps the halo edge from clipping
  const c = size / 2;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  g.fillStyle = particleColor(r, params.colours);
  const disc = (radius, alpha) => {
    g.globalAlpha = alpha;
    g.beginPath();
    g.arc(c, c, radius, 0, Math.PI * 2);
    g.fill();
  };
  disc(outer, group.haloOpacity);
  g.globalCompositeOperation = 'destination-out';
  disc(inner, 1);
  g.globalCompositeOperation = 'source-over';
  disc(inner, group.coreOpacity);
  return { canvas, half: c };
}

function spriteFor(r, group) {
  if (!sprites.has(group)) sprites.set(group, []);
  return (sprites.get(group)[r] ??= makeSprite(r, group));
}

const handFlames = makeFlames(21, params.hands);
const leftIrisFlames = makeFlames(4, params.eyes);
const rightIrisFlames = makeFlames(4, params.eyes);
const mouthFlames = makeFlames(20, params.mouth);
const allFlames = [...handFlames, ...leftIrisFlames, ...rightIrisFlames, ...mouthFlames];
const handSwitch = new HandSwitch();
const stepper = new FixedStep(60, 5);

const holisticInput = document.getElementById('holistic');
const snapSwitchInput = document.getElementById('snap-switch');
const mirrorInput = document.getElementById('mirror');
const syncInput = document.getElementById('sync');
const makeCanvas = () => Object.assign(document.createElement('canvas'), { width: WIDTH, height: HEIGHT });
// held is the frame being detected, shown is the last one whose landmarks have all arrived
const held = makeCanvas();
const shown = makeCanvas();
const staged = { face: null, leftHand: null, rightHand: null };
let hasShown = false;

const syncing = () => syncInput.checked && channels.every((c) => c.ready);

function makeChannels(holistic) {
  const specs = holistic
    ? [['holistic', ['face', 'leftHand', 'rightHand']]]
    : [['face', ['face']], ['hand', ['leftHand', 'rightHand']]];
  return specs.map(([kind, parts]) => ({ kind, parts, worker: null, ready: false, inFlight: false, delegate: null, fps: 0, lastNow: 0 }));
}

// Browsers restore form state on reload, so the checkbox is read rather than assumed off
let channels = makeChannels(holisticInput.checked);

let renderer = null;
let contours = null;
let objectUrl = null;
let running = false;
let lastVideoTime = -1;
let lastFrameNow = 0;
let lastTimestamp = 0;
let generation = 0;
let landmarks = { face: null, leftHand: null, rightHand: null };
let runLabel = '';
let glide = null;
let lit = true;
const snaps = { left: new SnapDetector(params.snap), right: new SnapDetector(params.snap) };

const VERT = `#version 300 es
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
  v_uv = a_uv;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const HEAD = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 o;
// Every texture is uploaded or rendered y-up, while v_uv has its origin top-left
vec2 toTex(vec2 uv) { return vec2(uv.x, 1.0 - uv.y); }
`;

const FS_GRAY = `${HEAD}
uniform sampler2D u_src;
void main() {
  vec3 c = texture(u_src, toTex(v_uv)).rgb;
  // Channel swap is intentional: soul_flame.py applies RGB2GRAY weights to a BGR image
  float g = 0.114 * c.r + 0.587 * c.g + 0.299 * c.b;
  o = vec4(g, g, g, 1.0);
}`;

const FS_BLUR = `${HEAD}
uniform sampler2D u_src;
uniform vec2 u_texel;
uniform vec2 u_dir;
uniform float u_kernel[21];
// OpenCV's default border, BORDER_REFLECT_101: mirror about the outer texel centres
vec2 reflect101(vec2 t) {
  vec2 first = 0.5 * u_texel;
  vec2 last = 1.0 - first;
  vec2 a = abs(t - first) + first;
  return vec2(a.x > last.x ? 2.0 * last.x - a.x : a.x, a.y > last.y ? 2.0 * last.y - a.y : a.y);
}
void main() {
  vec2 uv = toTex(reflect101(v_uv));
  float s = 0.0;
  for (int i = 0; i < 21; i++) {
    s += texture(u_src, uv + (float(i) - 10.0) * u_dir).r * u_kernel[i];
  }
  o = vec4(s, s, s, 1.0);
}`;

const FS_DIVIDE = `${HEAD}
uniform sampler2D u_src;
uniform sampler2D u_src2;
void main() {
  float g = texture(u_src, toTex(v_uv)).r;
  float b = texture(u_src2, toTex(v_uv)).r;
  float d = b == 0.0 ? 0.0 : min(1.0, g * 256.0 / 255.0 / b);
  o = vec4(d, d, d, 1.0);
}`;

const FS_SKETCH = `${HEAD}
uniform sampler2D u_src;
uniform sampler2D u_src2;
void main() {
  float d = texture(u_src, toTex(v_uv)).r;
  float b = texture(u_src2, toTex(v_uv)).r;
  float v = d * b * 255.0 / 256.0;
  o = vec4(v, v, v, 1.0);
}`;

const FS_COMPOSITE = `${HEAD}
uniform sampler2D u_src;
uniform sampler2D u_src2;
void main() {
  vec3 sketch = texture(u_src, toTex(v_uv)).rgb;
  vec4 over = texture(u_src2, toTex(v_uv));
  vec3 c = mix(sketch, over.rgb, over.a);
  c.b = min(1.0, c.b * 1.7);
  o = vec4(c, 1.0);
}`;

function createRenderer(gl) {
  const compile = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader compile failed');
    return s;
  };
  const vert = compile(gl.VERTEX_SHADER, VERT);
  const program = (fragSrc) => {
    const p = gl.createProgram();
    gl.attachShader(p, vert);
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fragSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'program link failed');
    const locations = {};
    return { prog: p, u: (name) => (locations[name] ??= gl.getUniformLocation(p, name)) };
  };

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, 1, 0, 0, 1, 1, 1, 0, -1, -1, 0, 1, 1, -1, 1, 1]),
    gl.STATIC_DRAW,
  );
  for (const [loc, offset] of [[0, 0], [1, 8]]) {
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 16, offset);
  }

  const makeTexture = (filter) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  const makeTarget = () => {
    const tex = makeTexture(gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, WIDTH, HEIGHT, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { tex, fbo };
  };
  const videoTex = makeTexture(gl.LINEAR);
  const overlayTex = makeTexture(gl.LINEAR);
  const texGray = makeTarget();
  const texA = makeTarget();
  const texB = makeTarget();
  const texC = makeTarget();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, WIDTH, HEIGHT);

  const pGray = program(FS_GRAY);
  const pBlur = program(FS_BLUR);
  const pDiv = program(FS_DIVIDE);
  const pSketch = program(FS_SKETCH);
  const pComposite = program(FS_COMPOSITE);
  gl.useProgram(pBlur.prog);
  gl.uniform1fv(pBlur.u('u_kernel[0]'), gaussianKernel(KSIZE, SIGMA));
  gl.uniform2f(pBlur.u('u_texel'), 1 / WIDTH, 1 / HEIGHT);
  gl.disable(gl.BLEND);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);

  const upload = (tex, source) => {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, source);
  };
  const blurDir = (x, y) => {
    gl.useProgram(pBlur.prog);
    gl.uniform2f(pBlur.u('u_dir'), x, y);
  };
  const draw = (target, p, tex0, tex1 = null) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fbo : null);
    gl.useProgram(p.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex0.tex ?? tex0);
    gl.uniform1i(p.u('u_src'), 0);
    gl.activeTexture(gl.TEXTURE1);
    // Unbinds when unused, so a render target is never left where a sampler may read it
    gl.bindTexture(gl.TEXTURE_2D, tex1?.tex ?? tex1);
    if (tex1) gl.uniform1i(p.u('u_src2'), 1);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };

  return {
    render(source, overlayCanvas) {
      gl.bindVertexArray(vao);
      upload(videoTex, source);
      draw(texGray, pGray, videoTex);
      blurDir(1 / WIDTH, 0);
      draw(texA, pBlur, texGray);
      blurDir(0, 1 / HEIGHT);
      draw(texB, pBlur, texA);
      draw(texC, pDiv, texGray, texB);
      blurDir(1 / WIDTH, 0);
      draw(texA, pBlur, texC);
      blurDir(0, 1 / HEIGHT);
      draw(texB, pBlur, texA);
      draw(texGray, pSketch, texC, texB);
      upload(overlayTex, overlayCanvas);
      draw(null, pComposite, texGray, overlayTex);
    },
  };
}

function drawFlame(flame) {
  for (const p of flame.flameParticles) {
    const s = spriteFor(p.r, flame.params);
    ctx.drawImage(s.canvas, p.x - s.half, p.y - s.half);
  }
}

function drawFaceContours(face) {
  if (!contours) return;
  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgb(255,255,0)';
  ctx.beginPath();
  for (const c of contours) {
    const a = face[c.start];
    const b = face[c.end];
    if (!a || !b) continue;
    ctx.moveTo(a.x * WIDTH, a.y * HEIGHT);
    ctx.lineTo(b.x * WIDTH, b.y * HEIGHT);
  }
  ctx.stroke();
  ctx.fillStyle = 'rgb(255,0,255)';
  for (const lm of face) {
    ctx.beginPath();
    ctx.arc(lm.x * WIDTH, lm.y * HEIGHT, 1, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawOverlay(face, fps) {
  ctx.clearRect(0, 0, WIDTH, HEIGHT);
  if (face) drawFaceContours(face);
  ctx.font = '22px sans-serif';
  ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = 'rgb(0,255,0)';
  const rates = channels.map((c) => ` / ${c.kind} ${Math.trunc(c.fps)}`).join('');
  ctx.save();
  // CSS mirrors the whole canvas, so pre-flip the text
  if (mirrorInput.checked) ctx.setTransform(-1, 0, 0, 1, WIDTH, 0);
  ctx.fillText(`${Math.trunc(fps)} FPS${rates}`, 10, 70);
  ctx.restore();
  for (const f of leftIrisFlames) drawFlame(f);
  for (const f of rightIrisFlames) drawFlame(f);
  for (const f of mouthFlames) drawFlame(f);
  for (const f of handFlames) drawFlame(f);
}

function sendFrame(channel, now, source) {
  channel.inFlight = true;
  const target = channel.worker;
  const timestamp = Math.max(Math.floor(now), lastTimestamp + 1); // MediaPipe requires increasing timestamps
  lastTimestamp = timestamp;
  const frameGeneration = generation;
  createImageBitmap(source).then(
    (bitmap) => target.postMessage({ type: 'frame', bitmap, timestamp, generation: frameGeneration }, [bitmap]),
    (e) => {
      channel.inFlight = false;
      setStatus(`Frame capture failed: ${e.message}`, true);
    },
  );
}

function frame(now) {
  if (!running) return;
  requestAnimationFrame(frame);
  if (video.readyState < 2 || video.paused || video.ended || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;

  const dt = lastFrameNow ? (now - lastFrameNow) / 1000 : 0;
  lastFrameNow = now;

  const sync = syncing();
  if (!sync) {
    for (const channel of channels) {
      if (channel.ready && !channel.inFlight) sendFrame(channel, now, video);
    }
  } else if (channels.every((c) => !c.inFlight)) {
    held.getContext('2d').drawImage(video, 0, 0, WIDTH, HEIGHT);
    for (const channel of channels) sendFrame(channel, now, held);
  }

  const activeLandmarks = handSwitch.activeHand === 'left' ? landmarks.leftHand : landmarks.rightHand;
  // now is the frame's start, which can precede the switch
  const progress = glide ? Math.max(0, now - glide.start) / params.handSwitch.glideMs : 1;
  if (lit) placeHand(handFlames, activeLandmarks, params.handSwitch.arc, glide?.from, progress);
  else park(handFlames);
  placeIris(leftIrisFlames, landmarks.face, LEFT_IRIS_LANDMARKS, params.eyes);
  placeIris(rightIrisFlames, landmarks.face, RIGHT_IRIS_LANDMARKS, params.eyes);
  placeMouth(mouthFlames, landmarks.face, params.mouth);

  stepper.advance(dt, () => {
    for (const f of allFlames) f.step();
  });
  drawOverlay(landmarks.face, dt > 0 ? 1 / dt : 0);

  renderer.render(sync && hasShown ? shown : video, overlay);
}

function reportStatus() {
  if (!running) return;
  const loading = channels.filter((c) => !c.ready).map((c) => c.kind);
  const detail = loading.length
    ? `loading ${loading.join(' and ')} model${loading.length > 1 ? 's' : ''}`
    : `detection on the ${channels.map((c) => `${c.kind} ${c.delegate}`).join(' / ')} delegates`;
  setStatus(`Running: ${runLabel}, ${detail}`);
}

function startLoop(label) {
  runLabel = label;
  if (!running) {
    running = true;
    lastFrameNow = 0;
    lastVideoTime = -1;
    requestAnimationFrame(frame);
  }
  reportStatus();
}

function resetWorkers() {
  // One failed worker leaves face or hands uncovered, so all start over
  for (const channel of channels) {
    if (channel.worker) channel.worker.terminate();
    channel.worker = null;
    channel.ready = false;
    channel.inFlight = false;
    channel.delegate = null;
    channel.fps = 0;
    channel.lastNow = 0;
  }
  contours = null;
}

function moveFlame(change) {
  const before = handSwitch.activeHand;
  change();
  if (handSwitch.activeHand === before) return;
  // Parked flames have no visible position to glide from
  const from = handFlames[0].x === PARK.x ? null : handFlames.map(({ x, y }) => ({ x, y }));
  glide = from && { from, start: performance.now() };
}

function onSnap(side) {
  const next = flameAfterSnap({ hand: handSwitch.activeHand, lit }, side, snapSwitchInput.checked);
  handSwitch.activeHand = next.hand;
  lit = next.lit;
}

function onWorkerMessage(channel, msg) {
  if (msg.type === 'ready') {
    channel.ready = true;
    channel.delegate = msg.delegate;
    if (msg.contours) contours = msg.contours;
    reportStatus();
    return;
  }
  if (msg.type === 'error') {
    resetWorkers();
    setStatus(`Detection init error (${channel.kind}): ${msg.message}`, true);
    return;
  }
  if (msg.type !== 'result') return;
  channel.inFlight = false;
  // The frame came from a previous source
  if (msg.generation !== generation) return;
  const sync = syncing();
  const target = sync ? staged : landmarks;
  const found = channel.kind === 'hand' ? assignSides(msg, target.face) : msg;
  for (const part of channel.parts) target[part] = found[part];
  if (sync && channels.every((c) => !c.inFlight)) {
    Object.assign(landmarks, staged);
    shown.getContext('2d').drawImage(held, 0, 0);
    hasShown = true;
  }
  const now = performance.now();
  channel.fps = channel.lastNow ? 1000 / (now - channel.lastNow) : 0;
  channel.lastNow = now;
  // Runs between renders, so a hand toggle applies on the next render, as in soul_flame.py
  if (channel.parts.includes('leftHand')) {
    moveFlame(() => handSwitch.update(found.leftHand, found.rightHand, now / 1000));
    for (const side of ['left', 'right']) {
      if (snaps[side].update(found[`${side}Hand`], now)) moveFlame(() => onSnap(side));
    }
  }
  if (msg.error) setStatus(`Detection failed: ${msg.error}`, true);
}

function ensureWorkers() {
  for (const channel of channels) {
    if (channel.worker) continue;
    const worker = new Worker(`./detect.worker.js?kind=${channel.kind}`, { type: 'module' });
    worker.onmessage = (e) => onWorkerMessage(channel, e.data);
    worker.onerror = (e) => {
      resetWorkers();
      setStatus(`Detection worker error (${channel.kind}): ${e.message || 'failed to load'}`, true);
    };
    channel.worker = worker;
  }
}

holisticInput.addEventListener('change', () => {
  resetWorkers();
  channels = makeChannels(holisticInput.checked);
  generation++;
  hasShown = false;
  Object.assign(staged, { face: null, leftHand: null, rightHand: null });
  landmarks = { face: null, leftHand: null, rightHand: null };
  if (!running) return;
  ensureWorkers();
  reportStatus();
});

syncInput.addEventListener('change', () => {
  Object.assign(staged, landmarks);
  hasShown = false;
});

function detachVideo() {
  glide = null;
  lit = true;
  hasShown = false;
  Object.assign(staged, { face: null, leftHand: null, rightHand: null });
  generation++;
  landmarks = { face: null, leftHand: null, rightHand: null };
  for (const channel of channels) {
    channel.fps = 0;
    channel.lastNow = 0;
  }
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
  if (!renderer) return;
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
    ensureWorkers();
    startLoop('webcam');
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
    ensureWorkers();
    startLoop(`"${name}", looping`);
  } catch (e) {
    setStatus(`Video error: ${e.message}`, true);
  }
}

fileInput.addEventListener('change', () => {
  const file = fileInput.files && fileInput.files[0];
  if (file && renderer) playVideo(file, file.name);
});

sampleBtn.addEventListener('click', () => {
  if (renderer) playVideo('./sampleVideo.webm', 'sampleVideo.webm');
});

video.addEventListener('error', () => {
  if (video.error) setStatus(`Video error: ${video.error.message || video.error.code}`, true);
});

video.muted = true;
const gl = glCanvas.getContext('webgl2', { alpha: false, antialias: false });
if (!gl) {
  setStatus('WebGL2 is not available in this browser.', true);
  startBtn.disabled = true;
  fileInput.disabled = true;
  sampleBtn.disabled = true;
} else {
  try {
    renderer = createRenderer(gl);
  } catch (e) {
    setStatus(`Renderer error: ${e.message}`, true);
    startBtn.disabled = true;
    fileInput.disabled = true;
    sampleBtn.disabled = true;
  }
}
