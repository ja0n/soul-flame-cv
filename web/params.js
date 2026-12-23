// No DOM or storage access at import time, so node --test can load this file

const FLAME = {
  sizeMin: 3,
  sizeMax: 9,
  rise: 7,
  variationX: 1,
  variationY: 0,
  burnMin: 0.1,
  burnMax: 0.4,
  count: 15,
  spawnWidth: 5,
  coreOpacity: 133 / 255,
  haloOpacity: 11 / 255,
  haloScale: 4,
  maxRadius: 3,
};

export const DEFAULTS = {
  eyes: { ...FLAME, jitter: 15 },
  mouth: { ...FLAME, jitter: 15, openPx: 36 },
  hands: { ...FLAME, sizeMax: 12, count: 75, maxRadius: 4 },
  colours: { large: '#4164e8', medium: '#6dc5e8', small: '#32325c' },
  // arc is the peak height as a fraction of the distance travelled
  handSwitch: { glideMs: 450, arc: 0.25, snapSwitches: false },
  // Distances are in palm lengths, to work at any distance from the camera
  snap: { touch: 0.3, apart: 0.5, curl: 0.2, holdMs: 80, windowMs: 200, cooldownMs: 500 },
  view: { mirror: true, sync: false, holistic: false },
};

// Saved values can be outdated or corrupt, so only known keys of the right type are kept
export function mergeParams(saved) {
  const params = structuredClone(DEFAULTS);
  for (const [group, values] of Object.entries(params)) {
    for (const key of Object.keys(values)) {
      const value = saved?.[group]?.[key];
      if (typeof value === typeof values[key] && (typeof value !== 'number' || Number.isFinite(value))) values[key] = value;
    }
  }
  return params;
}
