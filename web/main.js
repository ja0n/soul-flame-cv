import {
  HEIGHT,
  LEFT_IRIS_LANDMARKS,
  RIGHT_IRIS_LANDMARKS,
  WIDTH,
  FaceTracker,
  FixedStep,
  assignSides,
  HandSwitch,
  headShape,
  SnapDetector,
  flameAfterSnap,
  gaussianKernel,
  handShape,
  makeFlames,
  particleColor,
  particleSize,
  placeHand,
  PARK,
  park,
  placeIris,
  placeMouth,
} from './flame.js';
import { createPanel, loadParams } from './panel.js';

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

const params = loadParams();

const handFlames = makeFlames(21, params.hands);
const leftIrisFlames = makeFlames(4, params.eyes);
const rightIrisFlames = makeFlames(4, params.eyes);
const mouthFlames = makeFlames(20, params.mouth);
// In drawing order
const allFlames = [...leftIrisFlames, ...rightIrisFlames, ...mouthFlames, ...handFlames];
const handSwitch = new HandSwitch();
let faceTracker = new FaceTracker();
const stepper = new FixedStep(60, 5);

const makeCanvas = () => Object.assign(document.createElement('canvas'), { width: WIDTH, height: HEIGHT });
// held is the frame being detected, shown is the last one whose landmarks have all arrived
const held = makeCanvas();
const shown = makeCanvas();
const staged = { face: null, leftHand: null, rightHand: null };
let hasShown = false;

const syncing = () => params.view.sync && channels.every((c) => c.ready);

function makeChannels(holistic) {
  const specs = holistic
    ? [['holistic', ['face', 'leftHand', 'rightHand']]]
    : [['face', ['face']], ['hand', ['leftHand', 'rightHand']], ['pose', []]];
  return specs.map(([kind, parts]) => ({ kind, parts, worker: null, ready: false, inFlight: false, delegate: null, fps: 0, lastNow: 0 }));
}

let channels = makeChannels(params.view.holistic);

let renderer = null;
let contours = null;
let tesselation = null;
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
  o = vec4(mix(sketch, over.rgb, over.a), 1.0);
}`;

const FS_BOOST = `${HEAD}
uniform sampler2D u_src;
void main() {
  vec3 c = texture(u_src, toTex(v_uv)).rgb;
  o = vec4(c.rg, min(1.0, c.b * 1.7), 1.0);
}`;

// Positions are in pixels, y down and z away from the camera
const TO_CLIP = `
const vec2 SIZE = vec2(${WIDTH}.0, ${HEIGHT}.0);
const float Z_RANGE = 4000.0;
vec4 toClip(vec3 p) {
  return vec4(p.x / SIZE.x * 2.0 - 1.0, 1.0 - p.y / SIZE.y * 2.0, clamp(p.z / Z_RANGE, -1.0, 1.0), 1.0);
}
`;

const VS_SHAPE = `#version 300 es
layout(location = 0) in vec3 a_pos;
uniform vec3 u_center;
uniform mat3 u_axes;
${TO_CLIP}
void main() { gl_Position = toClip(u_center + u_axes * a_pos); }`;

const FS_SHAPE = `#version 300 es
precision highp float;
void main() {}`;

const VS_PARTICLE = `#version 300 es
layout(location = 0) in vec2 a_corner;
layout(location = 1) in vec4 a_ball; // x, y, z, core radius
layout(location = 2) in vec4 a_color; // rgb, halo radius
layout(location = 3) in vec3 a_look; // core opacity, halo opacity, hidden by (0 nothing, 1 head, 2 hand)
out vec2 v_offset;
flat out vec2 v_radii;
flat out vec4 v_color;
flat out vec3 v_look;
${TO_CLIP}
void main() {
  float reach = max(a_ball.w, a_color.w) + 1.0;
  v_offset = a_corner * reach;
  v_radii = vec2(a_ball.w, a_color.w);
  v_color = vec4(a_color.rgb, clamp(a_ball.z / Z_RANGE, -1.0, 1.0) * Z_RANGE);
  v_look = a_look;
  gl_Position = toClip(vec3(a_ball.xy + v_offset, 0.0));
}`;

const FS_PARTICLE = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D u_head;
uniform sampler2D u_hand;
uniform float u_soft;
in vec2 v_offset;
flat in vec2 v_radii;
flat in vec4 v_color; // rgb, z
flat in vec3 v_look;
out vec4 o;
${TO_CLIP}
void main() {
  float d = length(v_offset);
  vec2 inside = clamp(v_radii - d + 0.5, 0.0, 1.0);
  // The bright core replaces the halo instead of blending, as pygame.draw.circle does
  float alpha = mix(v_look.y * inside.y, v_look.x, inside.x);
  ivec2 at = ivec2(gl_FragCoord.xy);
  float depth = 1.0;
  if (v_look.z == 1.0) depth = texelFetch(u_head, at, 0).r;
  if (v_look.z == 2.0) depth = texelFetch(u_hand, at, 0).r;
  float behind = v_color.w - (depth * 2.0 - 1.0) * Z_RANGE;
  if (depth < 1.0) alpha *= 1.0 - smoothstep(0.0, u_soft, behind);
  o = vec4(v_color.rgb, alpha);
}`;

const FS_SHOW_SHAPE = `${HEAD}
uniform sampler2D u_src;
void main() {
  float depth = texture(u_src, toTex(v_uv)).r;
  if (depth == 1.0) discard;
  float bands = fract((depth * 2.0 - 1.0) * 4000.0 / 20.0);
  o = vec4(1.0, 0.4 + 0.5 * bands, 0.1, 0.6);
}`;

const FLOATS_PER_PARTICLE = 11;

function sphere(rows = 16, columns = 24) {
  const at = (row, column) => {
    const a = (Math.PI * row) / rows;
    const b = (2 * Math.PI * column) / columns;
    return [Math.sin(a) * Math.cos(b), Math.cos(a), Math.sin(a) * Math.sin(b)];
  };
  const points = [];
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < columns; j++) {
      const [a, b, c, d] = [at(i, j), at(i, j + 1), at(i + 1, j), at(i + 1, j + 1)];
      points.push(...a, ...b, ...c, ...c, ...b, ...d);
    }
  }
  return new Float32Array(points);
}

// Open tube of radius 1 along y, from 0 to 1
function tube(sides = 12) {
  const points = [];
  for (let i = 0; i < sides; i++) {
    const [[ax, az], [bx, bz]] = [i, i + 1].map((k) => [Math.cos((2 * Math.PI * k) / sides), Math.sin((2 * Math.PI * k) / sides)]);
    points.push(ax, 0, az, bx, 0, bz, ax, 1, az, ax, 1, az, bx, 0, bz, bx, 1, bz);
  }
  return new Float32Array(points);
}

const rgb = (hex) => [1, 3, 5].map((i) => (parseInt(hex.slice(i, i + 2), 16) || 0) / 255);

let particleData = new Float32Array(0);

function packParticles(flames) {
  const count = flames.reduce((n, f) => n + f.flameParticles.length, 0);
  if (particleData.length < count * FLOATS_PER_PARTICLE) particleData = new Float32Array(count * FLOATS_PER_PARTICLE);
  const colours = [0, 1, 2, 3, 4].map((r) => rgb(particleColor(r, params.colours)));
  let i = 0;
  for (const { flameParticles, params: group } of flames) {
    const sizes = [0, 1, 2, 3, 4].map((r) => particleSize(r, group));
    const isHand = group === params.hands;
    const hiddenBy = isHand ? (params.depth.hideHand ? 2 : 0) : params.depth.hide ? 1 : 0;
    for (const p of flameParticles) {
      const size = sizes[p.r];
      particleData[i++] = p.x;
      particleData[i++] = p.y;
      particleData[i++] = p.z;
      particleData[i++] = size;
      particleData[i++] = colours[p.r][0];
      particleData[i++] = colours[p.r][1];
      particleData[i++] = colours[p.r][2];
      particleData[i++] = size * group.haloScale;
      particleData[i++] = group.coreOpacity;
      particleData[i++] = group.haloOpacity;
      particleData[i++] = hiddenBy;
    }
  }
  return count;
}

function createRenderer(gl) {
  const compile = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader compile failed');
    return s;
  };
  const vert = compile(gl.VERTEX_SHADER, VERT);
  const program = (fragSrc, vertex = vert) => {
    const p = gl.createProgram();
    gl.attachShader(p, vertex);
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
  const texScene = makeTarget();
  const makeDepthTarget = () => {
    const tex = makeTexture(gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, WIDTH, HEIGHT, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, tex, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    return { tex, fbo };
  };
  // Separate, as hand depths are not comparable with the face's
  const headDepth = makeDepthTarget();
  const handDepth = makeDepthTarget();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, WIDTH, HEIGHT);

  const pGray = program(FS_GRAY);
  const pBlur = program(FS_BLUR);
  const pDiv = program(FS_DIVIDE);
  const pSketch = program(FS_SKETCH);
  const pComposite = program(FS_COMPOSITE);
  const pBoost = program(FS_BOOST);
  const pShape = program(FS_SHAPE, compile(gl.VERTEX_SHADER, VS_SHAPE));
  const pParticle = program(FS_PARTICLE, compile(gl.VERTEX_SHADER, VS_PARTICLE));
  const pShowShape = program(FS_SHOW_SHAPE);

  const makeMesh = (data) => {
    const mesh = { vao: gl.createVertexArray(), buffer: gl.createBuffer(), count: data ? data.length / 3 : 0 };
    gl.bindVertexArray(mesh.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffer);
    if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    return mesh;
  };
  const ball = makeMesh(sphere());
  const pipe = makeMesh(tube());
  const faceMesh = makeMesh(null);

  const particleVao = gl.createVertexArray();
  const particleBuffer = gl.createBuffer();
  gl.bindVertexArray(particleVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, 1, 1, 1, -1, -1, 1, -1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, particleBuffer);
  for (const [loc, size, offset] of [[1, 4, 0], [2, 4, 16], [3, 3, 32]]) {
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, FLOATS_PER_PARTICLE * 4, offset);
    gl.vertexAttribDivisor(loc, 1);
  }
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

  const drawMesh = (mesh, center, axes) => {
    gl.uniform3fv(pShape.u('u_center'), center);
    gl.uniformMatrix3fv(pShape.u('u_axes'), false, axes.flat());
    gl.bindVertexArray(mesh.vao);
    gl.drawArrays(gl.TRIANGLES, 0, mesh.count);
  };

  const drawDepth = (target, drawShape) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.enable(gl.DEPTH_TEST);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.useProgram(pShape.prog);
    drawShape();
    gl.disable(gl.DEPTH_TEST);
  };

  const drawHead = (face) => {
    if (!face) return;
    const { center, axes } = headShape(face, params.depth.headSize);
    drawMesh(ball, center, axes);
    if (!tesselation) return;
    // Every three edges close a triangle, so their start points are its corners
    const points = new Float32Array(tesselation.length * 3);
    tesselation.forEach(({ start }, i) => {
      points.set([face[start].x * WIDTH, face[start].y * HEIGHT, face[start].z * WIDTH], i * 3);
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, faceMesh.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
    faceMesh.count = tesselation.length;
    drawMesh(faceMesh, [0, 0, 0], [1, 0, 0, 0, 1, 0, 0, 0, 1]);
  };

  const drawHand = (hand) => {
    for (const { from, to, radius } of handShape(hand, params.depth.handSize)) {
      const [x, y, z] = to.map((v, i) => v - from[i]);
      const flat = Math.hypot(x, y);
      const long = Math.hypot(flat, z) || 1;
      // A bone pointing at the camera has no flat part
      const side = flat ? [y / flat, -x / flat, 0] : [1, 0, 0];
      const front = [(side[1] * z) / long, (-side[0] * z) / long, (side[0] * y - side[1] * x) / long];
      drawMesh(pipe, from, [side.map((v) => v * radius), [x, y, z], front.map((v) => v * radius)]);
      for (const end of [from, to]) drawMesh(ball, end, [radius, 0, 0, 0, radius, 0, 0, 0, radius]);
    }
  };

  const drawParticles = (flames) => {
    const count = packParticles(flames);
    gl.bindFramebuffer(gl.FRAMEBUFFER, texScene.fbo);
    gl.useProgram(pParticle.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, headDepth.tex);
    gl.uniform1i(pParticle.u('u_head'), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, handDepth.tex);
    gl.uniform1i(pParticle.u('u_hand'), 1);
    gl.uniform1f(pParticle.u('u_soft'), params.depth.softPx);
    gl.bindVertexArray(particleVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, particleBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, particleData.subarray(0, count * FLOATS_PER_PARTICLE), gl.DYNAMIC_DRAW);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
  };

  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  return {
    render(source, overlayCanvas, face, hand, flames) {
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
      draw(texScene, pComposite, texGray, overlayTex);
      const { hide, showHead, hideHand, showHand } = params.depth;
      drawDepth(headDepth, () => drawHead(hide || showHead ? face : null));
      drawDepth(handDepth, () => drawHand(hideHand || showHand ? hand : null));
      gl.enable(gl.BLEND);
      gl.bindVertexArray(vao);
      if (showHead) draw(texScene, pShowShape, headDepth);
      if (showHand) draw(texScene, pShowShape, handDepth);
      drawParticles(flames);
      gl.disable(gl.BLEND);
      gl.bindVertexArray(vao);
      draw(null, pBoost, texScene);
    },
  };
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
  if (params.view.mirror) ctx.setTransform(-1, 0, 0, 1, WIDTH, 0);
  ctx.fillText(`${Math.trunc(fps)} FPS${rates}`, 10, 70);
  ctx.restore();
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
  const wanted = channels.filter((c) => c.kind !== 'pose' || faceTracker.needsPose(now));
  if (!sync) {
    for (const channel of wanted) {
      if (channel.ready && !channel.inFlight) sendFrame(channel, now, video);
    }
  } else if (channels.every((c) => !c.inFlight)) {
    held.getContext('2d').drawImage(video, 0, 0, WIDTH, HEIGHT);
    for (const channel of wanted) sendFrame(channel, now, held);
  }

  const activeLandmarks = handSwitch.activeHand === 'left' ? landmarks.leftHand : landmarks.rightHand;
  // now is the frame's start, which can precede the switch
  const progress = glide ? Math.max(0, now - glide.start) / params.handSwitch.glideMs : 1;
  if (lit) placeHand(handFlames, activeLandmarks, { ...params.hands, arc: params.handSwitch.arc }, glide?.from, progress);
  else park(handFlames);
  placeIris(leftIrisFlames, landmarks.face, LEFT_IRIS_LANDMARKS, params.eyes);
  placeIris(rightIrisFlames, landmarks.face, RIGHT_IRIS_LANDMARKS, params.eyes);
  placeMouth(mouthFlames, landmarks.face, params.mouth);

  stepper.advance(dt, () => {
    for (const f of allFlames) f.step();
  });
  drawOverlay(landmarks.face, dt > 0 ? 1 / dt : 0);

  renderer.render(sync && hasShown ? shown : video, overlay, landmarks.face, activeLandmarks, allFlames);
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
  tesselation = null;
}

function moveFlame(change) {
  const before = handSwitch.activeHand;
  change();
  if (handSwitch.activeHand === before) return;
  // Parked flames have no visible position to glide from
  const from = handFlames[0].x === PARK.x ? null : handFlames.map(({ x, y, z }) => ({ x, y, z }));
  glide = from && { from, start: performance.now() };
}

function onSnap(side) {
  const next = flameAfterSnap({ hand: handSwitch.activeHand, lit }, side, params.handSwitch.snapSwitches);
  handSwitch.activeHand = next.hand;
  lit = next.lit;
}

function onWorkerMessage(channel, msg) {
  if (msg.type === 'ready') {
    channel.ready = true;
    channel.delegate = msg.delegate;
    if (msg.contours) contours = msg.contours;
    if (msg.tesselation) tesselation = msg.tesselation;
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
  if (channel.kind !== 'hand') target.face = faceTracker.update(found, performance.now());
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

function switchModel() {
  resetWorkers();
  channels = makeChannels(params.view.holistic);
  generation++;
  hasShown = false;
  faceTracker = new FaceTracker();
  Object.assign(staged, { face: null, leftHand: null, rightHand: null });
  landmarks = { face: null, leftHand: null, rightHand: null };
  if (!running) return;
  ensureWorkers();
  reportStatus();
}

const applyView = {
  mirror: () => glCanvas.classList.toggle('mirrored', params.view.mirror),
  sync: () => {
    Object.assign(staged, landmarks);
    hasShown = false;
  },
  holistic: switchModel,
};

function detachVideo() {
  glide = null;
  lit = true;
  hasShown = false;
  faceTracker = new FaceTracker();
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

applyView.mirror();
createPanel(params, (key) => applyView[key]()).catch((e) => {
  setStatus(`Settings panel unavailable: ${e.message}`, true);
});
