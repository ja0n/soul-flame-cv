import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  assignSides,
  FLAME_START,
  LEFT_IRIS_LANDMARKS,
  MOUTH_LANDMARKS,
  RIGHT_IRIS_LANDMARKS,
  FaceTracker,
  Flame,
  FlameParticle,
  FixedStep,
  HandSwitch,
  SnapDetector,
  turnFace,
  flameAfterSnap,
  gaussianKernel,
  glideDuration,
  HandDepth,
  handShape,
  headShape,
  landmarkMedian,
  makeFlames,
  median,
  mouthGapPx,
  particleColor,
  particleSize,
  placeHand,
  placeIris,
  placeMouth,
  randomStray,
} from './flame.js';
import { DEFAULTS, mergeParams } from './params.js';

const { eyes, mouth, hands } = DEFAULTS;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const lms = (pts) => pts.map(([x, y]) => ({ x, y, z: 0 }));
const face = (n = 478) =>
  Array.from({ length: n }, (_, i) => ({ x: (i % 50) / 100, y: Math.floor(i / 50) / 100, z: 0 }));
const isParked = (f) => f.x === -500 && f.y === -500;

test('particle: initial state, motion and burn-down', () => {
  const rng = mulberry32(7);
  const p = new FlameParticle(100, 200, 3, hands, rng);
  assert.equal(p.r, 3);
  assert.equal(p.originalR, 3);
  assert.ok([0.1, 0.2, 0.3, 0.4].some((b) => Math.abs(p.burnRate - b) < 1e-12));

  const burn = p.burnRate;
  p.update();
  assert.equal(p.y, 196);
  assert.ok(Number.isInteger(p.x) && p.x >= 97 && p.x <= 103);
  assert.ok(Math.abs(p.originalR - (3 - burn)) < 1e-12);
  assert.equal(p.r, Math.trunc(p.originalR));
});

test('particle: radius never drops below 1 while burning', () => {
  const p = new FlameParticle(0, 0, 1, hands);
  p.burnRate = 0.5;
  p.originalR = 1.2;
  p.update();
  assert.ok(Math.abs(p.originalR - 0.7) < 1e-12);
  assert.equal(p.r, 1); // trunc(0.7) == 0 -> clamped
  p.update();
  p.update();
  assert.ok(p.originalR <= 0);
  assert.equal(p.r, 1);
});

test('flame: expired particles are reborn at the anchor and not updated that frame', () => {
  const rng = mulberry32(3);
  const f = new Flame(10, 20, { ...eyes, count: 3 }, rng);
  assert.equal(f.flameParticles.length, 3);
  for (const p of f.flameParticles) p.originalR = 0;

  f.step();
  assert.equal(f.flameParticles.length, 3);
  for (const p of f.flameParticles) {
    assert.equal(p.y, 20);
    assert.ok(p.x >= 5 && p.x <= 15);
    assert.ok(p.r >= 1 && p.r <= 3);
    assert.equal(p.originalR, p.r);
  }

  const before = f.flameParticles.map((p) => p.y);
  f.step();
  f.flameParticles.forEach((p, i) => assert.ok(p.y < before[i]));
});

test('flame: first spawn uses radii 1..4, respawns use the flame maxRadius', () => {
  const f = new Flame(0, 0, { ...hands, count: 500, maxRadius: 2 }, mulberry32(11));
  assert.equal(f.flameParticles.length, 500);
  assert.ok(f.flameParticles.some((p) => p.r === 4));
  for (const p of f.flameParticles) p.originalR = 0;
  f.step();
  for (const p of f.flameParticles) assert.ok(p.r >= 1 && p.r <= 2);
});

test('makeFlames: 21 hand flames of 75 particles anchored at 375,325', () => {
  const flames = makeFlames(21, hands);
  assert.equal(flames.length, 21);
  for (const f of flames) {
    assert.equal(f.x, FLAME_START.x);
    assert.equal(f.y, FLAME_START.y);
    assert.equal(f.flameParticles.length, 75);
  }
});

test('particle colour and size follow the stage of life', () => {
  const { large, medium, small } = DEFAULTS.colours;
  assert.deepEqual([4, 3, 2, 1].map((r) => particleColor(r, DEFAULTS.colours)), [large, large, medium, small]);
  for (const group of [eyes, mouth, hands]) assert.deepEqual([1, 2, 3, 4].map((r) => particleSize(r, group)), [3, 6, 9, 12]);
  assert.equal(particleSize(4, { ...hands, sizeMax: 30 }), 30);
  assert.equal(particleSize(4, { ...eyes, sizeMin: 20, sizeMax: 1 }), 1);
});

test('median: odd, even and flattened hand landmarks', () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 3, 2]), 2.5);
  assert.ok(Number.isNaN(median([])));
  const hand = lms(Array.from({ length: 21 }, (_, i) => [i, i]));
  assert.equal(landmarkMedian(hand), 10);
});

test('hand switch: needs more than 0.12 s of proximity, then locks until the hands separate', () => {
  const near = lms(Array.from({ length: 21 }, () => [0.5, 0.5]));
  const near2 = lms(Array.from({ length: 21 }, () => [0.55, 0.55]));
  const far = lms(Array.from({ length: 21 }, () => [0.9, 0.9]));
  const sw = new HandSwitch();
  assert.equal(sw.activeHand, 'left');

  assert.equal(sw.update(near, far, 1.0), 'left');
  assert.equal(sw.lastSwitch, null);
  assert.equal(sw.lockSwitch, false);

  assert.equal(sw.update(near, near2, 2.0), 'left');
  assert.equal(sw.lastSwitch, 2.0);
  assert.equal(sw.update(near, near2, 2.0625), 'left');
  assert.equal(sw.update(near, near2, 2.125), 'right');
  assert.equal(sw.lockSwitch, true);
  assert.equal(sw.lastSwitch, null);

  assert.equal(sw.update(near, near2, 2.5), 'right');
  assert.equal(sw.update(near, near2, 5.0), 'right');

  assert.equal(sw.update(near, far, 6.0), 'right'); // separation only releases the lock
  assert.equal(sw.lockSwitch, false);
  assert.equal(sw.update(near, near2, 6.01), 'left'); // stale timer: toggles immediately
  assert.equal(sw.lockSwitch, true);
});

test('hand switch: 0.10 boundary and medians kept while a hand is lost', () => {
  const a = lms(Array.from({ length: 21 }, () => [0.5, 0.5]));
  const b = lms(Array.from({ length: 21 }, () => [0.6, 0.6]));
  const sw = new HandSwitch();
  assert.equal(sw.update(a, b, 1.0), 'left');
  assert.equal(sw.lastSwitch, 1.0); // gap of exactly 0.10 counts as close

  sw.update(null, null, 1.5);
  sw.update([], [], 1.5);
  assert.equal(sw.leftMedian, 0.5);
  assert.equal(sw.rightMedian, 0.6);

  const onlyLeft = new HandSwitch();
  onlyLeft.update(a, null, 1.0);
  assert.equal(onlyLeft.rightMedian, null);
  assert.equal(onlyLeft.lastSwitch, null);
  onlyLeft.update(null, a, 1.1);
  assert.equal(onlyLeft.leftMedian, 0.5);
  assert.equal(onlyLeft.lastSwitch, 1.1);
});

test('hand: landmarks move the flames, a lost hand parks them off screen', () => {
  const flames = makeFlames(21, hands);
  const parked = () => flames.every((f) => f.x === -500 && f.y === -500);
  placeHand(flames, null);
  assert.ok(parked());

  const hand = lms(Array.from({ length: 21 }, (_, i) => [i / 40, 0.25]));
  placeHand(flames, hand);
  flames.forEach((f, i) => {
    assert.equal(f.x, (i / 40) * 800);
    assert.equal(f.y, 150);
  });
  placeHand(flames, null);
  assert.ok(parked());
});

test('iris: all four flames sit on the highest-index iris point', () => {
  const f = face();
  f[474] = { x: 0.1, y: 0.1 };
  f[475] = { x: 0.2, y: 0.2 };
  f[476] = { x: 0.3, y: 0.3 };
  f[477] = { x: 0.4, y: 0.5 };
  const flames = makeFlames(4, eyes);
  placeIris(flames, f, LEFT_IRIS_LANDMARKS, eyes);
  assert.ok(flames.every((fl) => Math.abs(fl.x - 320) <= 15 && Math.abs(fl.y - 300) <= 15));

  f[469] = { x: 0.1, y: 0.1 };
  f[472] = { x: 0.6, y: 0.2 };
  placeIris(flames, f, RIGHT_IRIS_LANDMARKS, eyes);
  assert.ok(flames.every((fl) => Math.abs(fl.x - 480) <= 15 && Math.abs(fl.y - 120) <= 15));

  placeIris(flames, face(468), LEFT_IRIS_LANDMARKS, eyes); // no refined landmarks
  assert.ok(flames.every(isParked));
  placeIris(flames, null, RIGHT_IRIS_LANDMARKS, eyes);
  assert.ok(flames.every(isParked));
});

function faceWithMouth(lowerY) {
  const f = face();
  MOUTH_LANDMARKS.forEach((i, k) => {
    f[i] = { x: (k + 1) / 100, y: k < 10 ? 0.5 : lowerY };
  });
  return f;
}

test('mouth: flames only when the vertical span exceeds 36 px, each on its own landmark', () => {
  assert.equal(MOUTH_LANDMARKS.length, 20);
  assert.deepEqual([...MOUTH_LANDMARKS], [...MOUTH_LANDMARKS].sort((a, b) => a - b));

  const closed = faceWithMouth(0.561); // 300 vs 336
  assert.equal(mouthGapPx(closed), 36);
  const flames = makeFlames(20, mouth);
  placeMouth(flames, closed, mouth);
  assert.ok(flames.every(isParked));

  const open = faceWithMouth(0.562); // 300 vs 337
  assert.equal(mouthGapPx(open), 37);
  placeMouth(flames, open, mouth);
  flames.forEach((fl, k) => {
    const lm = open[MOUTH_LANDMARKS[k]];
    assert.ok(Math.abs(fl.x - Math.trunc(lm.x * 800)) <= 15);
    assert.ok(Math.abs(fl.y - Math.trunc(lm.y * 600)) <= 15);
  });

  placeMouth(flames, null, mouth);
  assert.ok(flames.every(isParked));
  assert.equal(mouthGapPx(face(10)), null);
});

test('fixed step: 60 Hz accumulator with at most five catch-up steps', () => {
  const s = new FixedStep(60, 5);
  let ticks = 0;
  const tick = () => ticks++;
  assert.equal(s.advance(0, tick), 0);
  assert.equal(s.advance(1 / 60, tick), 1);
  assert.equal(s.advance(0.05, tick), 3);
  assert.equal(s.advance(1, tick), 5);
  assert.ok(s.acc < s.step);
  assert.equal(ticks, 9);
});

test('gaussian kernel: 21 taps, symmetric, normalised', () => {
  const k = gaussianKernel(21, 3.5);
  assert.equal(k.length, 21);
  let sum = 0;
  for (let i = 0; i < 21; i++) {
    sum += k[i];
    assert.ok(Math.abs(k[i] - k[20 - i]) < 1e-7);
  }
  assert.ok(Math.abs(sum - 1) < 1e-6);
  assert.equal(k[10], Math.max(...k));
});

test('hand sides follow position, falling back to the label without a face', () => {
  const at = (x) => [{ x, y: 0.5 }];
  const nose = [null, { x: 0.5, y: 0.5 }];
  const [a, b] = [at(0.8), at(0.2)];
  assert.deepEqual(assignSides({ leftHand: b, rightHand: a }, nose), { leftHand: a, rightHand: b });
  assert.deepEqual(assignSides({ leftHand: null, rightHand: a }, nose), { leftHand: a, rightHand: null });
  assert.deepEqual(assignSides({ leftHand: b, rightHand: null }, nose), { leftHand: null, rightHand: b });
  assert.deepEqual(assignSides({ leftHand: null, rightHand: a }, null), { leftHand: null, rightHand: a });
});

test('hand switch: the flame stays put until both hands have been seen', () => {
  const sw = new HandSwitch();
  const hand = [{ x: 0.05, y: 0.05 }];
  for (const now of [0, 1, 2]) assert.equal(sw.update(null, null, now), 'left');
  for (const now of [3, 4, 5]) assert.equal(sw.update(hand, null, now), 'left');
});

test('hand switch: flames glide to the new hand, waiting while it is hidden', () => {
  const flames = makeFlames(21, hands);
  const from = flames.map(() => ({ x: 100, y: 100, z: 40 }));
  const hand = lms(Array.from({ length: 21 }, () => [0.625, 1 / 6]));
  const at = (x, y) => flames.every((f) => f.x === x && f.y === y);
  placeHand(flames, hand, { arc: 0.25 }, from, 0);
  assert.ok(at(100, 100));
  placeHand(flames, hand, { arc: 0.25 }, from, 0.25);
  assert.ok(flames[0].x > 300, 'leaves fast');
  placeHand(flames, hand, { arc: 0.25 }, from, 1 - Math.cbrt(0.5));
  assert.ok(Math.hypot(flames[0].x - 300, flames[0].y) < 1e-6, 'peaks a quarter of the distance above the line');
  placeHand(flames, hand, { arc: 0.25 }, from, 1);
  assert.ok(at(500, 100));
  assert.equal(flames[0].z, 0, 'depth glides too');
  placeHand(flames, null, { arc: 0.25 }, from, 0.5);
  assert.ok(at(100, 100));
  placeHand(flames, null, { arc: 0.25 }, from, 1);
  assert.ok(at(-500, -500));
});

// Fingertips are in palm lengths from the wrist
function handWith(thumb, middle) {
  const at = ([x, y]) => ({ x: 0.5, y: 0.5, world: { x: x * 0.09, y: y * 0.09, z: 0 } });
  const hand = Array.from({ length: 21 }, () => at([0, 0]));
  hand[9] = at([0, 1]);
  hand[4] = at(thumb);
  hand[12] = at(middle);
  return hand;
}
const ready = handWith([0.4, 1.1], [0.3, 1.5]);
const released = handWith([0.6, 1.2], [0.2, 0.6]);
const opened = handWith([0.9, 0.9], [0, 1.9]);

function play(frames, detector = new SnapDetector(DEFAULTS.fingerSnap)) {
  return frames.filter(([now, hand]) => detector.update(hand, now)).map(([now]) => now);
}

test('snap: close fingertips then a curled middle finger', () => {
  assert.deepEqual(play([[0, ready], [66, released], [132, released]]), [66], 'one frame of touch is enough');
  assert.deepEqual(play([[0, ready], [66, null], [132, released]]), [132], 'survives a lost frame');
  assert.deepEqual(play([[0, ready], [66, released], [250, ready], [400, released]]), [66, 400], 'two in a row');
});

test('snap: ignores an opened pinch, a slow release, a curl from an open hand and a repeat', () => {
  assert.deepEqual(play([[0, ready], [66, opened]]), []);
  assert.deepEqual(play([[0, ready], [400, released]]), []);
  assert.deepEqual(play([[0, opened], [66, released]]), []);
  assert.deepEqual(play([[0, ready], [66, released], [132, ready], [198, released]]), [66]);
});

test('snap action: lights, puts out, moves, or only switches', () => {
  assert.deepEqual(flameAfterSnap({ hand: 'left', lit: true }, 'left', false), { hand: 'left', lit: false });
  assert.deepEqual(flameAfterSnap({ hand: 'left', lit: false }, 'left', false), { hand: 'left', lit: true });
  assert.deepEqual(flameAfterSnap({ hand: 'left', lit: true }, 'right', false), { hand: 'right', lit: true });
  assert.deepEqual(flameAfterSnap({ hand: 'left', lit: true }, 'left', true), { hand: 'right', lit: true });
  assert.deepEqual(flameAfterSnap({ hand: 'left', lit: false }, 'left', true), { hand: 'right', lit: true });
});

test('params: edits apply to burning flames', () => {
  const group = { ...hands, rise: 10, variationX: 0, count: 5 };
  const flame = new Flame(100, 300, group, mulberry32(5));
  const p = flame.flameParticles[0];
  const { x, y, r } = p;
  flame.step();
  assert.deepEqual([p.x, p.y], [x, y - (10 - r)]);

  group.variationY = 2;
  const drops = flame.flameParticles.map((q) => [q, q.y - (10 - q.r)]);
  flame.step();
  assert.ok(drops.some(([q, still]) => q.y !== still));

  group.count = 8;
  flame.step();
  assert.equal(flame.flameParticles.length, 8);
  group.count = 0;
  flame.step();
  assert.equal(flame.flameParticles.length, 0);
});

test('params: burn rates span the chosen range', () => {
  const rates = new Flame(0, 0, { ...hands, burnMin: 0.5, burnMax: 0.8, count: 200 }, mulberry32(9)).flameParticles.map((p) => p.burnRate);
  assert.ok(Math.abs(Math.min(...rates) - 0.5) < 1e-9 && Math.abs(Math.max(...rates) - 0.8) < 1e-9);
});

test('params: saved values are merged only when valid', () => {
  assert.deepEqual(mergeParams(null), DEFAULTS);
  assert.deepEqual(mergeParams('junk'), DEFAULTS);
  const merged = mergeParams({
    hands: { sizeMax: 20, rise: '9', count: null, unknown: 1 },
    view: { mirror: false, sync: 'no' },
    colours: 3,
    gone: { a: 1 },
  });
  assert.deepEqual(merged, {
    ...DEFAULTS,
    hands: { ...hands, sizeMax: 20 },
    view: { ...DEFAULTS.view, mirror: false },
  });
  merged.eyes.sizeMin = 99;
  assert.notEqual(DEFAULTS.eyes.sizeMin, 99);
});

// Ears, top, chin and eyes in face widths from the middle of the head, as measured on a real face
function turnedFace(degrees) {
  const points = { 234: [-0.5, 0, 0], 454: [0.5, 0, 0], 10: [0, -0.8, -0.55], 152: [0, 0.8, -0.4], 168: [0, -0.2, -0.57], 472: [-0.25, -0.2, -0.45], 477: [0.25, -0.2, -0.45] };
  const a = (degrees * Math.PI) / 180;
  const f = face();
  for (const [i, [x, y, z]] of Object.entries(points)) {
    const turned = [x * Math.cos(a) - z * Math.sin(a), y, x * Math.sin(a) + z * Math.cos(a)];
    f[i] = { x: 0.5 + turned[0] * 0.2, y: 0.5 + (turned[1] * 0.2 * 800) / 600, z: turned[2] * 0.2 };
  }
  return f;
}

test('depth: eye flames float in front of the face, and the far one goes behind when it turns', () => {
  const depths = (degrees) => {
    const f = turnedFace(degrees);
    const [left, right] = [makeFlames(4, eyes), makeFlames(4, eyes)];
    placeIris(left, f, LEFT_IRIS_LANDMARKS, eyes);
    placeIris(right, f, RIGHT_IRIS_LANDMARKS, eyes);
    return { far: left[0].z, near: right[0].z, bridge: f[168].z * 800, step: left[0].spawn(1).z };
  };
  const front = depths(0);
  assert.ok(front.far < front.bridge && front.near < front.bridge);
  assert.equal(front.step, front.far, 'particles are born at the flame depth');
  const turned = depths(60);
  assert.ok(turned.far > turned.bridge, 'far eye is behind the nose bridge');
  assert.ok(turned.near < turned.bridge);
});

test('depth: particles drift in z only when asked to', () => {
  const drift = (variationZ) => {
    const flame = new Flame(0, 0, { ...eyes, variationZ }, mulberry32(4));
    flame.step();
    return flame.flameParticles.some((p) => p.z !== 0);
  };
  assert.equal(drift(0), false);
  assert.equal(drift(undefined), false);
  assert.equal(drift(1), true);
});

test('head shape: turns with the face and stays under it', () => {
  assert.equal(headShape(null), null);
  const reach = ({ center, axes }, p) => {
    const d = p.map((v, i) => v - center[i]);
    return Math.hypot(...axes.map((a) => (d[0] * a[0] + d[1] * a[1] + d[2] * a[2]) / (a[0] ** 2 + a[1] ** 2 + a[2] ** 2)));
  };
  for (const degrees of [0, 45, 90]) {
    const f = turnedFace(degrees);
    const head = headShape(f);
    for (const i of [10, 152, 168, 472, 477]) assert.ok(reach(head, [f[i].x * 800, f[i].y * 600, f[i].z * 800]) > 1, `${degrees}: ${i}`);
    const forward = head.axes[2];
    const angle = (Math.atan2(forward[0], -forward[2]) * 180) / Math.PI;
    assert.ok(Math.abs(angle - degrees) < 1, `${degrees} vs ${angle}`);
  }
});

// Nose, eyes, ears and mouth corners as the pose model orders them, in face widths
const HEAD = [
  [1, 0, 0.1, -0.68], [362, 0.12, -0.2, -0.43], [473, 0.25, -0.2, -0.45], [263, 0.35, -0.2, -0.35], [133, -0.12, -0.2, -0.43],
  [468, -0.25, -0.2, -0.45], [33, -0.35, -0.2, -0.35], [454, 0.5, 0, 0], [234, -0.5, 0, 0], [291, 0.2, 0.4, -0.45], [61, -0.2, 0.4, -0.45],
];
function headAt(degrees, shift = 0) {
  const a = (degrees * Math.PI) / 180;
  const f = face();
  for (const [i, x, y, z] of HEAD) {
    f[i] = {
      x: 0.5 + shift + (x * Math.cos(a) - z * Math.sin(a)) * 0.2,
      y: 0.5 + (y * 0.2 * 800) / 600,
      z: (x * Math.sin(a) + z * Math.cos(a)) * 0.2,
    };
  }
  // The pose model's depth is unreliable, so make sure it is ignored
  return { face: f, pose: HEAD.map(([i]) => ({ x: f[i].x, y: f[i].y, z: NaN })) };
}
const yawOf = (f) => (Math.atan2(f[454].z - f[234].z, f[454].x - f[234].x) * 180) / Math.PI;

test('side view: a known face follows the pose points', () => {
  const known = headAt(40);
  for (const degrees of [40, 60, 85]) {
    const turned = turnFace(known, headAt(degrees, 0.1).pose);
    const real = headAt(degrees, 0.1).face;
    assert.ok(Math.abs(yawOf(turned) - degrees) < 1, `${degrees} vs ${yawOf(turned)}`);
    for (const i of [1, 473]) assert.ok(Math.hypot((turned[i].x - real[i].x) * 800, (turned[i].y - real[i].y) * 600) < 2);
  }
  assert.ok(Math.abs(yawOf(turnFace(headAt(-40), headAt(-80).pose)) + 80) < 1);
});

test('side view: the pose takes over when the face is lost and lets go when both are', () => {
  const tracker = new FaceTracker();
  assert.equal(tracker.needsPose(0), true);
  assert.equal(tracker.update({ pose: headAt(80).pose }, 0), null, 'nothing to turn before a face was seen');
  const { face: seen, pose } = headAt(20);
  assert.equal(tracker.update({ face: seen }, 100), seen);
  tracker.update({ pose }, 110);
  assert.equal(tracker.needsPose(200), false);
  assert.equal(tracker.needsPose(1200), true, 'refreshed now and then');
  tracker.update({ face: headAt(50).face }, 1300);
  assert.equal(tracker.needsPose(1300), true);
  tracker.update({ pose: headAt(50).pose }, 1310);

  assert.ok(Math.abs(yawOf(tracker.update({ face: null }, 1340)) - 50) < 1, 'keeps the last face until a pose arrives');
  let shown = yawOf(tracker.update({ pose: headAt(75).pose }, 1350));
  assert.ok(shown > 50 && shown < 65, 'eases in');
  for (let now = 1380; now < 1800; now += 30) shown = yawOf(tracker.update({ pose: headAt(75).pose }, now));
  assert.ok(Math.abs(shown - 75) < 2);

  shown = yawOf(tracker.update({ face: headAt(50).face }, 1810));
  assert.ok(shown > 60, 'eases back');
  assert.ok(tracker.update({ face: null, pose: null }, 1900));
  assert.equal(tracker.update({ face: null }, 2400), null);
});

test('hand depth: particles start all around the hand, in proportion to its size', () => {
  // A palm of 120 px, tilted so half its length is depth
  const hand = lms(Array.from({ length: 21 }, () => [0.5, 0.5]));
  hand[9] = { x: 0.5 + 96 / 800, y: 0.5, z: 72 / 800 };
  const flames = makeFlames(21, hands);
  placeHand(flames, hand, { wrap: 0.5 });
  const depths = Array.from({ length: 200 }, () => flames[9].spawn(1).z);
  assert.ok(depths.every((z) => z >= 72 - 60 && z <= 72 + 60));
  assert.ok(Math.min(...depths) < 72 - 40 && Math.max(...depths) > 72 + 40);
  placeHand(flames, hand, { behind: 0.5 });
  assert.equal(flames[9].spawn(1).z, 72 + 60);

  assert.deepEqual(handShape(null), []);
  const bones = handShape(hand, 2);
  assert.equal(new Set(bones.flatMap(({ from, to }) => [from, to].map(String))).size, 2);
  assert.ok(Math.abs(Math.max(...bones.map((b) => b.radius)) - 0.17 * 120 * 2) < 1e-9);
});

test('hand against face: looking bigger means closer, whatever the tilt', () => {
  const f = headAt(0).face;
  // scale is in pixels per metre
  const handOf = (scale, tilt = 0) =>
    Array.from({ length: 21 }, (_, i) => {
      const world = { x: (i % 5) * 0.02, y: Math.floor(i / 5) * 0.04 * Math.cos(tilt), z: Math.floor(i / 5) * 0.04 * Math.sin(tilt) };
      return { x: (world.x * scale) / 800, y: (world.y * scale) / 600, z: 0, world };
    });
  const offsetOf = (hand, bias = 0) => {
    const depth = new HandDepth();
    depth.update(hand, f, bias, 0);
    return depth.offset;
  };
  const same = 160 / 0.14;
  assert.ok(Math.abs(offsetOf(handOf(same))) < 1e-6);
  assert.ok(Math.abs(offsetOf(handOf(same, 1))) < 1e-6);
  assert.ok(Math.abs(offsetOf(handOf(same * 2)) + 400) < 1e-6);
  assert.ok(offsetOf(handOf(same * 0.8)) > 150);
  assert.ok(Math.abs(offsetOf(handOf(same), 0.5) + 80) < 1e-6);

  const depth = new HandDepth();
  depth.update(handOf(same * 2), f, 0, 0);
  depth.update(null, f, 0, 100);
  assert.ok(Math.abs(depth.offset + 400) < 1e-6, 'kept while the hand is lost');
  depth.update(handOf(same), f, 0, 200);
  assert.ok(Math.abs(depth.offset + 300) < 1e-6, 'eases');
  depth.update(handOf(same), f, 0, 5000);
  assert.ok(Math.abs(depth.offset) < 1e-6, 'starts afresh');
  depth.update(lms(Array.from({ length: 21 }, () => [0.5, 0.5])), f, 0, 5100);
  assert.ok(Math.abs(depth.offset) < 1e-6, 'ignores a hand without its 3D shape');
  assert.equal(handShape(handOf(same), 1, 50)[0].from[2], 50);
});

test('hand shape: covers the skin beside the thumb and the outer palm', () => {
  // In palm lengths
  const joints = { 0: [0, 0], 1: [0.35, 0.2], 2: [0.65, 0.45], 5: [0.25, 0.95], 9: [0, 1], 13: [-0.2, 0.92], 17: [-0.4, 0.8] };
  const hand = lms(Array.from({ length: 21 }, (_, i) => (joints[i] ?? [0, 1]).map((v, k) => 0.5 + (v * 100) / [800, 600][k])));
  const at = (i) => [hand[i].x * 800, hand[i].y * 600];
  const covered = (p) =>
    handShape(hand).some(({ from, to, radius }) => {
      const [dx, dy] = [to[0] - from[0], to[1] - from[1]];
      const t = Math.max(0, Math.min(1, ((p[0] - from[0]) * dx + (p[1] - from[1]) * dy) / (dx * dx + dy * dy || 1)));
      return Math.hypot(p[0] - from[0] - t * dx, p[1] - from[1] - t * dy) <= radius;
    });
  for (let i = 0; i <= 10; i++) {
    for (let j = 0; j <= 10 - i; j++) {
      const p = [0, 1].map((k) => (i * at(1)[k] + j * at(2)[k] + (10 - i - j) * at(5)[k]) / 10);
      assert.ok(covered(p), `gap at ${p}`);
    }
  }
  const fromWrist = ([x, y]) => [400 + x * 100, 300 + y * 100];
  assert.ok(covered(fromWrist([-0.38, 0.3])), 'outer palm');
  assert.ok(!covered(fromWrist([-0.6, 0.3])), 'beside the hand');
});

test('hand switch: flames scatter on the way but leave and land in place', () => {
  const rng = mulberry32(1);
  const from = Array.from({ length: 21 }, () => ({ x: 100, y: 300, z: 0, stray: randomStray(rng) }));
  const hand = lms(from.map(() => [0.625, 0.5]));
  const spread = (t, scatter) => {
    const flames = makeFlames(21, hands);
    placeHand(flames, hand, { scatter }, from, t);
    const xs = flames.map((f) => f.x);
    const ys = flames.map((f) => f.y);
    return Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  };
  assert.ok(spread(0.3, 0.5) > 40);
  assert.ok(spread(0.3, 1) > spread(0.3, 0.5));
  for (const [t, scatter] of [[0, 1], [0.3, 0], [1, 1]]) assert.ok(spread(t, scatter) < 1e-9);
});

test('hand switch: a longer way takes more time, a short hop still some', () => {
  const from = Array.from({ length: 21 }, () => ({ x: 100, y: 300 }));
  const took = (distance, ms = 450) => Math.round(glideDuration(from, lms(from.map(() => [(100 + distance) / 800, 0.5])), ms));
  assert.deepEqual([0, 60, 300, 600].map((d) => took(d)), [180, 180, 450, 900]);
  assert.equal(took(600, 100), 200);
});
