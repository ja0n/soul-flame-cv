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
  // distance keeps flames clear of the skin, in face widths
  eyes: { ...FLAME, jitter: 15, variationZ: 1, distance: 0.45 },
  mouth: { ...FLAME, jitter: 15, variationZ: 1, distance: 0.55, openPx: 36 },
  // Particles start up to wrap around a point behind the hand, in palm lengths
  hands: { ...FLAME, sizeMax: 12, count: 75, maxRadius: 4, variationZ: 1, wrap: 0.35, behind: 0.25 },
  colours: { large: '#4164e8', medium: '#6dc5e8', small: '#32325c' },
  // arc is the peak height as a fraction of the distance travelled
  // scatter, 0 to 1, is how far the flames stray on the way
  handSwitch: { glideMs: 450, arc: 0.25, scatter: 0.5, snapSwitches: true },
  // style is lit, spirit, edges or clean
  handEffect: { style: 'lit', strength: 0.8, speed: 1 },
  // In palm lengths. touch is loose, as fast snaps never look fully touching
  // Not named snap, as values saved for the old detector would override these
  fingerSnap: { touch: 0.8, curl: 0.7, windowMs: 250, cooldownMs: 300 },
  // handBias, in face widths, favours the front, as a hand behind the head is rarely seen
  // handBlur is in palm lengths, to keep distant fingers in shape
  depth: { hide: true, hideHand: true, handBlur: 0.07, softPx: 10, headSize: 1, handSize: 1, handBias: 0.5, showShapes: false },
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
