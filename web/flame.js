// No DOM access at import time, so node --test can load this file

export const WIDTH = 800;
export const HEIGHT = 600;

// Centre of particles.py's 750x650 default surface, not of the 800x600 canvas
export const FLAME_START = { x: 375, y: 325 };
// FlameParticle.max_radius only governs the first spawn; respawns use the Flame's maxRadius
export const INITIAL_MAX_RADIUS = 4;
export const PARK = { x: -500, y: -500 };

export const LEFT_IRIS_LANDMARKS = [474, 475, 476, 477];
export const RIGHT_IRIS_LANDMARKS = [469, 470, 471, 472];
// Iris points only exist with refined landmarks (468 face points + 10)
export const IRIS_LANDMARK_COUNT = 478;
// Ascending, the order find_mesh_in_face collects them in
export const MOUTH_LANDMARKS = [
  0, 17, 37, 39, 40, 61, 84, 91, 146, 181, 185, 267, 269, 270, 306, 314, 321, 375, 405, 409,
];

export function randInt(rng, lo, hi) {
  return lo + Math.floor(rng() * (hi - lo + 1));
}

export function particleColor(r, colours) {
  if (r >= 3) return colours.large;
  return r === 2 ? colours.medium : colours.small;
}

export function median(values) {
  if (values.length === 0) return NaN;
  const s = Array.from(values).sort((a, b) => a - b);
  const n = s.length;
  return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// np.median over the list of (x, y) tuples flattens all 42 values of a hand
export function landmarkMedian(landmarks) {
  const v = [];
  for (const lm of landmarks) v.push(lm.x, lm.y);
  return median(v);
}

// r is the stage of life, burning down to 1, and sets speed and colour
// z is in pixels like x, smaller is closer to the camera
export class FlameParticle {
  constructor(x, y, r, params, rng = Math.random, z = 0) {
    this.x = x;
    this.y = y;
    this.z = z;
    this.r = r;
    this.originalR = r;
    this.params = params;
    this.burnRate = params.burnMin + ((params.burnMax - params.burnMin) * randInt(rng, 0, 3)) / 3;
    this.rng = rng;
  }

  update() {
    const { rise, variationX, variationY, variationZ } = this.params;
    this.y -= rise - this.r;
    if (variationY) this.y += randInt(this.rng, -this.r, this.r) * variationY;
    this.x += randInt(this.rng, -this.r, this.r) * variationX;
    if (variationZ) this.z += randInt(this.rng, -this.r, this.r) * variationZ;
    this.originalR -= this.burnRate;
    this.r = Math.trunc(this.originalR);
    if (this.r <= 0) this.r = 1;
  }
}

// Separate from r, so resizing does not change the motion
export function particleSize(r, { sizeMin, sizeMax, maxRadius }) {
  return Math.max(1, Math.round(sizeMin + ((sizeMax - sizeMin) * (r - 1)) / (maxRadius - 1)));
}

export class Flame {
  // params is read live, so edits apply while the flame burns
  constructor(x, y, params, rng = Math.random) {
    this.x = x;
    this.y = y;
    this.z = 0;
    this.spreadZ = 0;
    this.params = params;
    this.rng = rng;
    this.flameParticles = Array.from({ length: params.count }, () => this.spawn(INITIAL_MAX_RADIUS));
  }

  spawn(maxRadius) {
    const { rng, params } = this;
    const x = this.x + randInt(rng, -params.spawnWidth, params.spawnWidth);
    const r = randInt(rng, 1, maxRadius);
    const z = this.spreadZ ? this.z + (rng() * 2 - 1) * this.spreadZ : this.z;
    return new FlameParticle(x, this.y, r, params, rng, z);
  }

  step() {
    const { count, maxRadius } = this.params;
    const alive = [];
    for (const p of this.flameParticles.slice(0, count)) {
      if (p.originalR <= 0) {
        // a reborn particle is not updated on the frame it spawns, as in particles.py
        alive.push(this.spawn(maxRadius));
        continue;
      }
      p.update();
      alive.push(p);
    }
    while (alive.length < count) alive.push(this.spawn(maxRadius));
    this.flameParticles = alive;
  }
}

export function makeFlames(count, params) {
  return Array.from({ length: count }, () => new Flame(FLAME_START.x, FLAME_START.y, params));
}

export class HandSwitch {
  constructor() {
    this.activeHand = 'left';
    this.lastSwitch = null;
    this.lockSwitch = false;
    this.leftMedian = null;
    this.rightMedian = null;
  }

  // now is in seconds
  update(leftLandmarks, rightLandmarks, now) {
    if (leftLandmarks && leftLandmarks.length) this.leftMedian = landmarkMedian(leftLandmarks);
    if (rightLandmarks && rightLandmarks.length) this.rightMedian = landmarkMedian(rightLandmarks);

    // Unlike soul_flame.py, whose initial zeros pass the flame before any hand appears
    if (this.leftMedian === null || this.rightMedian === null) return this.activeHand;

    if (Math.abs(this.leftMedian - this.rightMedian) <= 0.1) {
      if (this.lastSwitch === null) this.lastSwitch = now;
      if (now - this.lastSwitch > 0.12 && !this.lockSwitch) {
        this.activeHand = this.activeHand === 'right' ? 'left' : 'right';
        this.lastSwitch = null;
        this.lockSwitch = true;
      }
    } else {
      // lastSwitch stays stale as in soul_flame.py, so the next proximity toggles at once
      this.lockSwitch = false;
    }
    return this.activeHand;
  }
}

const WRIST = 0;
const THUMB_TIP = 4;
const MIDDLE_KNUCKLE = 9;
const MIDDLE_TIP = 12;

// The release is faster than a camera frame, so compare the hand before and after it
export class SnapDetector {
  constructor(params) {
    this.params = params;
    this.recent = [];
    this.lastSnap = -Infinity;
  }

  // now is in milliseconds
  update(landmarks, now) {
    const { touch, curl, windowMs, cooldownMs } = this.params;
    this.recent = this.recent.filter((r) => now - r.now <= windowMs);
    // Motion blur can hide the hand mid-snap, so a gap does not cancel it
    if (!landmarks?.[WRIST].world) return false;
    // In 3D, as a hand pointing at the camera looks curled in the image
    const dist = (a, b) => {
      const [p, q] = [landmarks[a].world, landmarks[b].world];
      return Math.hypot(p.x - q.x, p.y - q.y, p.z - q.z);
    };
    const palm = dist(WRIST, MIDDLE_KNUCKLE) || 1;
    const gap = dist(THUMB_TIP, MIDDLE_TIP) / palm;
    const reach = dist(WRIST, MIDDLE_TIP) / palm;
    // Unlike opening a pinch, a snap drives the middle finger into the palm
    const snapped =
      now - this.lastSnap >= cooldownMs && this.recent.some((r) => r.gap < touch && r.reach - reach >= curl);
    if (snapped) {
      this.lastSnap = now;
      this.recent = [];
    } else {
      this.recent.push({ now, gap, reach });
    }
    return snapped;
  }
}

export function flameAfterSnap({ hand, lit }, snapped, switchOnly) {
  if (switchOnly) return { hand: hand === 'left' ? 'right' : 'left', lit: true };
  return { hand: snapped, lit: !(lit && hand === snapped) };
}

// Particles move per step, so a fixed rate keeps flame speed independent of FPS
export class FixedStep {
  constructor(hz = 60, maxSteps = 5) {
    this.step = 1 / hz;
    this.maxSteps = maxSteps;
    this.acc = 0;
  }

  advance(dt, tick) {
    this.acc = Math.min(this.acc + dt, this.step * this.maxSteps);
    let n = 0;
    while (this.acc >= this.step && n < this.maxSteps) {
      tick();
      this.acc -= this.step;
      n++;
    }
    return n;
  }
}

const NOSE_TIP = 1;

// HandLandmarker's labels flip, so go by position: unmirrored, the left hand is on the image's right
export function assignSides(hands, face) {
  const found = [hands.leftHand, hands.rightHand].filter(Boolean);
  if (found.length === 2) {
    const [leftHand, rightHand] = found.sort((a, b) => b[0].x - a[0].x);
    return { leftHand, rightHand };
  }
  if (found.length === 0 || !face) return hands;
  const onLeft = found[0][0].x > face[NOSE_TIP].x;
  return { leftHand: onLeft ? found[0] : null, rightHand: onLeft ? null : found[0] };
}

export function park(flames) {
  for (const f of flames) {
    f.x = PARK.x;
    f.y = PARK.y;
  }
}

const GLIDE_REFERENCE_PX = 300;

// Short hops keep a minimum time, to stay visible
export function glideDuration(from, landmarks, msPerReference) {
  const total = from.reduce((sum, { x, y }, i) => sum + Math.hypot(landmarks[i].x * WIDTH - x, landmarks[i].y * HEIGHT - y), 0);
  return msPerReference * Math.max(0.4, total / from.length / GLIDE_REFERENCE_PX);
}

// Drawn once per glide, as new values every frame would make the flames shake
export const randomStray = (rng = Math.random) => {
  const [lag, x, y, turnX, turnY] = Array.from({ length: 5 }, () => rng() * 2 - 1);
  return { lag, x, y, turnX, turnY };
};
const NO_STRAY = { lag: 0, x: 0, y: 0, turnX: 0, turnY: 0 };

// from is where the flames were at a hand switch, t the progress from there
export function placeHand(flames, landmarks, { arc = 0, scatter = 0, wrap = 0, behind = 0, offset = 0 } = {}, from = null, t = 1) {
  park(flames);
  const gliding = from && t < 1;
  // Hands often hide each other while switching, so wait at the old one
  if (!landmarks && !gliding) return;
  const palm = landmarks ? palmLength(landmarks) : 0;
  const spreadZ = landmarks ? wrap * palm : flames[0].spreadZ;
  for (let i = 0; i < flames.length; i++) {
    const [x, y, z] = landmarks ? toPixels(landmarks[i]) : [];
    const to = landmarks ? { x, y, z: z + behind * palm + offset } : from[i];
    const a = gliding ? from[i] : to;
    const stray = a.stray ?? NO_STRAY;
    const k = gliding ? 1 - (1 - t ** (2 ** (stray.lag * scatter))) ** 3 : 1;
    const distance = Math.hypot(to.x - a.x, to.y - a.y);
    // Zero at both ends, so every flame leaves and lands in place
    const bow = gliding ? Math.sin(Math.PI * k) * distance : 0;
    const turn = gliding ? Math.sin(2 * Math.PI * k) * distance : 0;
    const drift = 0.3 * scatter;
    flames[i].x = a.x + (to.x - a.x) * k + drift * (stray.x * bow + stray.turnX * turn);
    flames[i].y = a.y + (to.y - a.y) * k - arc * bow + drift * (stray.y * bow + stray.turnY * turn);
    flames[i].z = a.z + (to.z - a.z) * k;
    flames[i].spreadZ = spreadZ;
  }
}

const px = (v, size) => Math.trunc(v * size);

// The outer palm and the skin beside the thumb have no landmark
const HEEL = 21;
const WEB = 22;

// Bones as [from, to, thickness in palm lengths]
const HAND_BONES = [
  ...[[0, 1], [0, 5], [0, 9], [0, 13], [0, 17], [1, 2], [0, HEEL], [HEEL, 17]].map((bone) => [...bone, 0.17]),
  ...[[1, 5], [2, 5], [1, 9], [1, WEB]].map((bone) => [...bone, 0.13]),
  ...[[2, 3], [3, 4], [5, 9], [5, 6], [9, 10], [13, 14], [17, 18]].map((bone) => [...bone, 0.11]),
  ...[[6, 7], [7, 8], [10, 11], [11, 12], [14, 15], [15, 16], [18, 19], [19, 20]].map((bone) => [...bone, 0.09]),
];

export const palmLength = (hand) => length(minus(toPixels(hand[MIDDLE_KNUCKLE]), toPixels(hand[WRIST])));

// Hand depths are relative to the wrist, so offset moves them to the face's
export function handShape(hand, size = 1, offset = 0) {
  if (!hand) return [];
  const palm = palmLength(hand);
  const points = hand.map(toPixels);
  const [wrist, ringKnuckle, pinkyKnuckle] = [0, 13, 17].map((i) => points[i]);
  points[HEEL] = wrist.map((v, i) => v + 0.3 * (pinkyKnuckle[i] - v) + 0.65 * (pinkyKnuckle[i] - ringKnuckle[i]));
  points[WEB] = points[2].map((v, i) => (v + points[5][i]) / 2);
  const at = (i) => [points[i][0], points[i][1], points[i][2] + offset];
  return HAND_BONES.map(([a, b, thickness]) => ({
    from: at(a),
    to: at(b),
    radius: thickness * palm * size,
  }));
}

const FACE_SIDES = [234, 454];
const FACE_TOP = 10;
const CHIN = 152;

const minus = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const scale = (a, k) => a.map((v) => v * k);
const length = (a) => Math.hypot(...a) || 1;
// Landmark z has about the same scale as x
const toPixels = ({ x, y, z }) => [x * WIDTH, y * HEIGHT, z * WIDTH];

function faceSides(face) {
  const [a, b] = FACE_SIDES.map((i) => toPixels(face[i]));
  const across = minus(b, a);
  return { across, width: length(across), middle: a.map((v, i) => (v + b[i]) / 2) };
}

const FACE_METRES = 0.14;
// A typical webcam's, which only sets how strongly distance counts
const FOCAL_PX = 800;
const HAND_FORGET_MS = 1000;

// Pixels per metre, from x and y alone so a tilted hand reads the same
function handScale(hand) {
  if (!hand[0].world) return null;
  const spread = (points) => {
    const middle = [0, 1].map((k) => points.reduce((sum, p) => sum + p[k], 0) / points.length);
    return Math.hypot(...points.flatMap((p) => [p[0] - middle[0], p[1] - middle[1]]));
  };
  return spread(hand.map(toPixels)) / spread(hand.map(({ world }) => [world.x, world.y]));
}

export class HandDepth {
  constructor() {
    this.offset = 0;
    this.seenAt = -Infinity;
  }

  // now is in milliseconds. bias is in face widths
  update(hand, face, bias, now) {
    const scale = hand && face && handScale(hand);
    if (!scale) return;
    const { width, middle } = faceSides(face);
    const offset = middle[2] + FOCAL_PX * (width / FACE_METRES / scale - 1) - bias * width;
    // Single readings are noisy, but a hand gone for a while starts afresh
    const ease = now - this.seenAt > HAND_FORGET_MS ? 1 : 0.25;
    this.offset += (offset - this.offset) * ease;
    this.seenAt = now;
  }
}

// Ellipsoid for the skull, which the face mesh lacks, sized to stay just under the face
export function headShape(face, size = 1) {
  if (!face) return null;
  const { across, width, middle } = faceSides(face);
  const right = scale(across, 1 / width);
  const top = toPixels(face[FACE_TOP]);
  const chin = toPixels(face[CHIN]);
  const rise = minus(top, chin);
  const upright = minus(rise, scale(right, dot(rise, right)));
  const up = scale(upright, 1 / length(upright));
  const forward = [
    right[1] * up[2] - right[2] * up[1],
    right[2] * up[0] - right[0] * up[2],
    right[0] * up[1] - right[1] * up[0],
  ];
  const height = dot(minus(top, middle), up) + dot(minus(chin, middle), up);
  const at = (i) => middle[i] + up[i] * (height / 2 + 0.15 * width) - forward[i] * 0.15 * width;
  return {
    center: [at(0), at(1), at(2)],
    axes: [scale(right, 0.52 * width * size), scale(up, 0.95 * width * size), scale(forward, 0.6 * width * size)],
  };
}

// Face mesh points under the pose model's head points: nose, eyes, ears and mouth corners
const POSE_ON_FACE = [1, 362, 473, 263, 133, 468, 33, 454, 234, 291, 61];
// Keeps the head's size steady, as noisy points can otherwise pass for a size change
const SCALE_STIFFNESS = 3;

function rotation([a, b, c]) {
  const [ca, cb, cc] = [a, b, c].map(Math.cos);
  const [sa, sb, sc] = [a, b, c].map(Math.sin);
  return [
    [cb * cc, sa * sb * cc - ca * sc, ca * sb * cc + sa * sc],
    [cb * sc, sa * sb * sc + ca * cc, ca * sb * sc - sa * cc],
    [-sb, sa * cb, ca * cb],
  ];
}

// Gauss-Jordan elimination with row swaps
function solve(matrix, vector) {
  const rows = matrix.map((row, i) => [...row, vector[i]]);
  for (let i = 0; i < rows.length; i++) {
    let pivot = i;
    for (let j = i + 1; j < rows.length; j++) if (Math.abs(rows[j][i]) > Math.abs(rows[pivot][i])) pivot = j;
    [rows[i], rows[pivot]] = [rows[pivot], rows[i]];
    rows.forEach((row, j) => {
      if (j === i) return;
      const k = row[i] / rows[i][i];
      for (let c = i; c < row.length; c++) row[c] -= k * rows[i][c];
    });
  }
  return rows.map((row, i) => row.at(-1) / row[i]);
}

// Uses only x and y of the new pose, as the pose model's depth is too rough
export function turnFace({ face, pose }, newPose) {
  const known = pose.map((p, i) => [p.x * WIDTH, p.y * HEIGHT, face[POSE_ON_FACE[i]].z * WIDTH]);
  const seen = newPose.map((p) => [p.x * WIDTH, p.y * HEIGHT]);
  const average = (points) => points[0].map((_, k) => points.reduce((sum, p) => sum + p[k], 0) / points.length);
  const from = average(known);
  const to = average(seen);
  const arms = known.map((p) => minus(p, from));
  const size = Math.sqrt(arms.reduce((sum, a) => sum + dot(a, a), 0) / arms.length) || 1;

  // Three angles, log scale and offset, by Gauss-Newton with numeric slopes
  let fit = [0, 0, 0, 0, 0, 0];
  const errors = (v) => {
    const turn = rotation(v);
    const grow = Math.exp(v[3]);
    const out = [SCALE_STIFFNESS * v[3]];
    arms.forEach((arm, i) => {
      for (const k of [0, 1]) out.push((grow * dot(turn[k], arm) - (seen[i][k] - to[k])) / size + v[4 + k]);
    });
    return out;
  };
  for (let step = 0; step < 12; step++) {
    const now = errors(fit);
    const slopes = fit.map((_, j) => errors(fit.map((v, k) => (k === j ? v + 1e-4 : v))).map((e, i) => (e - now[i]) / 1e-4));
    const sum = (a, b) => a.reduce((total, v, i) => total + v * b[i], 0);
    // The small diagonal term keeps an ambiguous pose solvable
    const normal = slopes.map((a, i) => slopes.map((b, j) => sum(a, b) + (i === j ? 1e-4 : 0)));
    const change = solve(normal, slopes.map((a) => -sum(a, now)));
    fit = fit.map((v, i) => v + Math.max(-0.5, Math.min(0.5, change[i])));
  }

  const turn = rotation(fit);
  const grow = Math.exp(fit[3]);
  return face.map((landmark) => {
    const arm = minus(toPixels(landmark), from);
    const [x, y, z] = turn.map((row) => grow * dot(row, arm));
    return { x: (x + to[0] + fit[4] * size) / WIDTH, y: (y + to[1] + fit[5] * size) / HEIGHT, z: (z + from[2]) / WIDTH };
  });
}

const TURNED = Math.sin((35 * Math.PI) / 180);
const POSE_REFRESH_MS = 1000;
const POSE_LOST_MS = 500;
const HANDOVER_MS = 300;

// The face model loses a face past about 60 degrees, so the pose carries the last known one
export class FaceTracker {
  constructor() {
    this.face = null;
    this.known = null; // A face and the pose seen with it
    this.knownAt = -Infinity;
    this.poseAt = -Infinity;
    this.estimatedAt = -Infinity;
    this.output = null;
  }

  // Skips most pose work while the face is easy to see. Times are in milliseconds
  needsPose(now) {
    if (!this.face || now - this.knownAt > POSE_REFRESH_MS) return true;
    const { across, width } = faceSides(this.face);
    return Math.abs(across[2]) / width > TURNED;
  }

  // A result has face, pose or both. Null means looked for but not found
  update({ face, pose }, now) {
    if (face !== undefined) {
      this.face = face;
      if (face) this.show(face, now);
    }
    if (pose) {
      this.poseAt = now;
      if (this.face) {
        this.known = { face: this.face, pose };
        this.knownAt = now;
      } else if (this.known) {
        this.estimatedAt = now;
        this.show(turnFace(this.known, pose), now);
      }
    }
    if (!this.face && now - this.poseAt > POSE_LOST_MS) this.output = null;
    return this.output;
  }

  // The two models disagree slightly and can alternate, so ease between them
  show(face, now) {
    const last = this.output;
    if (!last || now - this.estimatedAt > HANDOVER_MS) {
      this.output = face;
      return;
    }
    const ease = (a, b) => a + (b - a) * 0.35;
    this.output = face.map((p, i) => ({ x: ease(last[i].x, p.x), y: ease(last[i].y, p.y), z: ease(last[i].z, p.z) }));
  }
}

// Pushes away from the head's middle, so a turned head's far eye goes behind the face
export function flameDepth(face, landmark, distance) {
  const { width, middle } = faceSides(face);
  const point = toPixels(landmark);
  const out = minus(point, middle);
  return point[2] + (distance * width * out[2]) / length(out);
}

export function irisAnchor(landmarks, indices) {
  if (!landmarks || landmarks.length < IRIS_LANDMARK_COUNT) return null;
  let best = null;
  for (const i of indices) {
    if (landmarks[i] && (best === null || i > best.index)) best = { index: i, lm: landmarks[i] };
  }
  return best;
}

// find_mesh_in_face appends in landmark order, so the last iris point is the highest index
export function placeIris(flames, landmarks, indices, { jitter, distance }, rng = Math.random) {
  park(flames);
  const anchor = irisAnchor(landmarks, indices);
  if (!anchor) return;
  const x = px(anchor.lm.x, WIDTH);
  const y = px(anchor.lm.y, HEIGHT);
  const z = flameDepth(landmarks, anchor.lm, distance);
  for (const f of flames) {
    f.x = x + randInt(rng, -jitter, jitter);
    f.y = y + randInt(rng, -jitter, jitter);
    f.z = z;
  }
}

export function mouthGapPx(landmarks) {
  if (!landmarks) return null;
  let maxY = -Infinity;
  let minY = Infinity;
  for (const i of MOUTH_LANDMARKS) {
    const lm = landmarks[i];
    if (!lm) return null;
    const y = px(lm.y, HEIGHT);
    if (y > maxY) maxY = y;
    if (y < minY) minY = y;
  }
  return maxY - minY;
}

export function placeMouth(flames, landmarks, { jitter, distance, openPx }, rng = Math.random) {
  park(flames);
  const gap = mouthGapPx(landmarks);
  if (gap === null || gap <= openPx) return;
  for (let i = 0; i < flames.length && i < MOUTH_LANDMARKS.length; i++) {
    const lm = landmarks[MOUTH_LANDMARKS[i]];
    flames[i].x = px(lm.x, WIDTH) + randInt(rng, -jitter, jitter);
    flames[i].y = px(lm.y, HEIGHT) + randInt(rng, -jitter, jitter);
    flames[i].z = flameDepth(landmarks, lm, distance);
  }
}

export function gaussianKernel(ksize, sigma) {
  const k = new Float32Array(ksize);
  const c = (ksize - 1) / 2;
  let sum = 0;
  for (let i = 0; i < ksize; i++) {
    k[i] = Math.exp(-((i - c) ** 2) / (2 * sigma * sigma));
    sum += k[i];
  }
  for (let i = 0; i < ksize; i++) k[i] /= sum;
  return k;
}
