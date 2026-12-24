const CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0';
// One model per worker: a second one fails with "ModuleFactory not set"
const kind = new URL(self.location.href).searchParams.get('kind');

const TASKS = {
  holistic: {
    className: 'HolisticLandmarker',
    model: 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task',
    options: {},
  },
  face: {
    className: 'FaceLandmarker',
    model: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    options: {},
  },
  hand: {
    className: 'HandLandmarker',
    model: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
    options: { numHands: 2 },
  },
  pose: {
    className: 'PoseLandmarker',
    model: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
    options: {},
  },
};

// HandLandmarker assumes a mirrored image and ours is not, so a category names the other hand
const sideOf = (label) => (label === 'Right' ? 'leftHand' : 'rightHand');
const otherSide = (key) => (key === 'leftHand' ? 'rightHand' : 'leftHand');

// The 3D shape in metres travels with each point, to tell the hand's scale
const withWorld = (points, world) => points?.map((p, i) => ({ ...p, world: world?.[i] ?? null })) ?? null;

function splitHands(result) {
  const hands = { leftHand: null, rightHand: null };
  const points = result?.landmarks ?? [];
  const labels = result?.handedness ?? [];
  for (let i = 0; i < points.length; i++) {
    let key = sideOf(labels[i]?.[0]?.categoryName);
    // Both hands can get the same label
    if (hands[key]) key = otherSide(key);
    hands[key] = withWorld(points[i], result.worldLandmarks?.[i]);
  }
  return hands;
}

// The first 11 pose points are the head
const headOf = (points) => points?.[0]?.slice(0, 11) ?? null;

const EXTRACT = {
  face: (result) => ({ face: result?.faceLandmarks?.[0] ?? null }),
  hand: splitHands,
  pose: (result) => ({ pose: headOf(result?.landmarks) }),
  // Holistic names hands after the person's own side, so no mirroring correction
  holistic: (result) => ({
    face: result?.faceLandmarks?.[0] ?? null,
    pose: headOf(result?.poseLandmarks),
    leftHand: withWorld(result?.leftHandLandmarks?.[0], result?.leftHandWorldLandmarks?.[0]),
    rightHand: withWorld(result?.rightHandLandmarks?.[0], result?.rightHandWorldLandmarks?.[0]),
  }),
};
const extract = EXTRACT[kind] ?? splitHands;
const empty = extract(null);

let landmarker = null;

async function load() {
  const task = TASKS[kind];
  if (!task) throw new Error(`Unknown kind "${kind}"`);
  const vision = await import(`${CDN}/vision_bundle.mjs`);
  // true selects the module wasm loaders, which a module worker requires
  const fileset = await vision.FilesetResolver.forVisionTasks(`${CDN}/wasm`, true);
  const Landmarker = vision[task.className];
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: task.model, delegate },
    runningMode: 'VIDEO',
    ...task.options,
  });
  const contours = Landmarker.FACE_LANDMARKS_CONTOURS ?? null;
  const tesselation = Landmarker.FACE_LANDMARKS_TESSELATION ?? null;
  try {
    return { created: await Landmarker.createFromOptions(fileset, options('GPU')), contours, tesselation, delegate: 'GPU' };
  } catch {
    // Some browsers expose WebGL2 yet still refuse the GPU delegate
    return { created: await Landmarker.createFromOptions(fileset, options('CPU')), contours, tesselation, delegate: 'CPU' };
  }
}

load().then(
  ({ created, contours, tesselation, delegate }) => {
    landmarker = created;
    postMessage({ type: 'ready', contours, tesselation, delegate });
  },
  (e) => postMessage({ type: 'error', message: e?.message ?? String(e) }),
);

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type !== 'frame') return;
  const reply = (fields) => postMessage({ type: 'result', generation: msg.generation, ...fields });
  try {
    if (!landmarker) {
      reply(empty);
      return;
    }
    reply(extract(landmarker.detectForVideo(msg.bitmap, msg.timestamp)));
  } catch (err) {
    // Always answer, otherwise main keeps one frame in flight forever
    reply({ ...empty, error: err?.message ?? String(err) });
  } finally {
    msg.bitmap.close();
  }
};
