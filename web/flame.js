// No DOM access at import time, so node --test can load this file

export const WIDTH = 800;
export const HEIGHT = 600;

// Centre of particles.py's 750x650 default surface, not of the 800x600 canvas
export const FLAME_START = { x: 375, y: 325 };
// FlameParticle.max_radius only governs the first spawn; respawns use the Flame's maxRadius
export const INITIAL_MAX_RADIUS = 4;
export const GLIDE_MS = 450;
// Peak height as a fraction of the distance travelled
const GLIDE_ARC = 0.25;
export const PARK = { x: -500, y: -500 };

export const LEFT_IRIS_LANDMARKS = [474, 475, 476, 477];
export const RIGHT_IRIS_LANDMARKS = [469, 470, 471, 472];
// Iris points only exist with refined landmarks (468 face points + 10)
export const IRIS_LANDMARK_COUNT = 478;
// Ascending, the order find_mesh_in_face collects them in
export const MOUTH_LANDMARKS = [
  0, 17, 37, 39, 40, 61, 84, 91, 146, 181, 185, 267, 269, 270, 306, 314, 321, 375, 405, 409,
];
export const MOUTH_OPEN_PX = 36;
const JITTER = 15;
const SPAWN_X_JITTER = 5;

export function randInt(rng, lo, hi) {
  return lo + Math.floor(rng() * (hi - lo + 1));
}

// On-screen values: particles.py swaps red and blue after picking a colour
export function particleColor(r) {
  if (r === 4 || r === 3) return [65, 100, 232];
  if (r === 2) return [109, 197, 232];
  return [50, 50, 92];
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

export class FlameParticle {
  constructor(x, y, r, rng = Math.random) {
    this.x = x;
    this.y = y;
    this.r = r;
    this.originalR = r;
    this.burnRate = 0.1 * randInt(rng, 1, 4);
    this.rng = rng;
  }

  update() {
    this.y -= 7 - this.r;
    this.x += randInt(this.rng, -this.r, this.r);
    this.originalR -= this.burnRate;
    this.r = Math.trunc(this.originalR);
    if (this.r <= 0) this.r = 1;
  }
}

export class Flame {
  constructor(
    x = FLAME_START.x,
    y = FLAME_START.y,
    flameIntensity = 3,
    intensityRatio = 25,
    maxRadius = INITIAL_MAX_RADIUS,
    rng = Math.random,
  ) {
    this.x = x;
    this.y = y;
    this.flameIntensity = flameIntensity;
    this.intensityRatio = intensityRatio;
    this.maxRadius = maxRadius;
    this.rng = rng;
    this.flameParticles = [];
    for (let i = 0; i < flameIntensity * intensityRatio; i++) {
      this.flameParticles.push(
        new FlameParticle(
          x + randInt(rng, -SPAWN_X_JITTER, SPAWN_X_JITTER),
          y,
          randInt(rng, 1, INITIAL_MAX_RADIUS),
          rng,
        ),
      );
    }
  }

  step() {
    const alive = [];
    for (const p of this.flameParticles) {
      if (p.originalR <= 0) {
        // a reborn particle is not updated on the frame it spawns, as in particles.py
        alive.push(
          new FlameParticle(
            this.x + randInt(this.rng, -SPAWN_X_JITTER, SPAWN_X_JITTER),
            this.y,
            randInt(this.rng, 1, this.maxRadius),
            this.rng,
          ),
        );
        continue;
      }
      p.update();
      alive.push(p);
    }
    this.flameParticles = alive;
  }
}

export function makeFlames(count, intensity, ratio, maxRadius) {
  return Array.from({ length: count }, () => new Flame(FLAME_START.x, FLAME_START.y, intensity, ratio, maxRadius));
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

// Distances are in palm lengths, to work at any distance from the camera
export const SNAP = {
  touch: 0.3,
  apart: 0.5,
  curl: 0.2, // Drop of the middle fingertip towards the wrist
  holdMs: 80,
  windowMs: 200,
  cooldownMs: 500,
};

// The release is faster than a camera frame, so compare the hand before and after it
export class SnapDetector {
  constructor() {
    this.touchSince = null;
    this.lastTouch = null;
    this.touchReach = 0;
    this.lastSnap = -Infinity;
  }

  // now is in milliseconds
  update(landmarks, now) {
    if (this.lastTouch !== null && now - this.lastTouch > SNAP.windowMs) this.touchSince = this.lastTouch = null;
    // Motion blur can hide the hand mid-snap, so a gap does not cancel it
    if (!landmarks) return false;
    const dist = (a, b) =>
      Math.hypot((landmarks[a].x - landmarks[b].x) * WIDTH, (landmarks[a].y - landmarks[b].y) * HEIGHT);
    const palm = dist(WRIST, MIDDLE_KNUCKLE) || 1;
    const gap = dist(THUMB_TIP, MIDDLE_TIP) / palm;
    const reach = dist(WRIST, MIDDLE_TIP) / palm;
    if (gap < SNAP.touch) {
      this.touchSince ??= now;
      this.lastTouch = now;
      this.touchReach = reach;
      return false;
    }
    // Unlike opening a pinch, a snap drives the middle finger into the palm
    const snapped =
      this.touchSince !== null &&
      this.lastTouch - this.touchSince >= SNAP.holdMs &&
      now - this.lastSnap >= SNAP.cooldownMs &&
      gap > SNAP.apart &&
      this.touchReach - reach >= SNAP.curl;
    if (snapped) {
      this.lastSnap = now;
      this.touchSince = this.lastTouch = null;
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

// from is where the flames were at a hand switch, t the progress from there
export function placeHand(flames, landmarks, from = null, t = 1) {
  park(flames);
  const gliding = from && t < 1;
  // Hands often hide each other while switching, so wait at the old one
  if (!landmarks && !gliding) return;
  for (let i = 0; i < flames.length; i++) {
    const to = landmarks ? { x: landmarks[i].x * WIDTH, y: landmarks[i].y * HEIGHT } : from[i];
    const a = gliding ? from[i] : to;
    const k = gliding ? 1 - (1 - t) ** 3 : 1;
    const lift = gliding ? Math.sin(Math.PI * k) * GLIDE_ARC * Math.hypot(to.x - a.x, to.y - a.y) : 0;
    flames[i].x = a.x + (to.x - a.x) * k;
    flames[i].y = a.y + (to.y - a.y) * k - lift;
  }
}

const px = (v, size) => Math.trunc(v * size);

export function irisAnchor(landmarks, indices) {
  if (!landmarks || landmarks.length < IRIS_LANDMARK_COUNT) return null;
  let best = null;
  for (const i of indices) {
    if (landmarks[i] && (best === null || i > best.index)) best = { index: i, lm: landmarks[i] };
  }
  return best;
}

// find_mesh_in_face appends in landmark order, so the last iris point is the highest index
export function placeIris(flames, landmarks, indices, rng = Math.random) {
  park(flames);
  const anchor = irisAnchor(landmarks, indices);
  if (!anchor) return;
  const x = px(anchor.lm.x, WIDTH);
  const y = px(anchor.lm.y, HEIGHT);
  for (const f of flames) {
    f.x = x + randInt(rng, -JITTER, JITTER);
    f.y = y + randInt(rng, -JITTER, JITTER);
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

export function placeMouth(flames, landmarks, rng = Math.random) {
  park(flames);
  const gap = mouthGapPx(landmarks);
  if (gap === null || gap <= MOUTH_OPEN_PX) return;
  for (let i = 0; i < flames.length && i < MOUTH_LANDMARKS.length; i++) {
    const lm = landmarks[MOUTH_LANDMARKS[i]];
    flames[i].x = px(lm.x, WIDTH) + randInt(rng, -JITTER, JITTER);
    flames[i].y = px(lm.y, HEIGHT) + randInt(rng, -JITTER, JITTER);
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
