import { DEFAULTS, mergeParams } from './params.js';

const DAT_GUI = 'https://cdn.jsdelivr.net/npm/dat.gui@0.7.9/build/dat.gui.module.js';
const STORAGE_KEY = 'soul-flame-params';

export function loadParams() {
  try {
    return mergeParams(JSON.parse(localStorage.getItem(STORAGE_KEY)));
  } catch {
    return mergeParams(null);
  }
}

function saveParams(params) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(params));
  } catch {
    // Storage can be full or blocked
  }
}

// [key, label, min, max, step]
const FLAME_CONTROLS = [
  ['sizeMin', 'size min (px)', 1, 40, 1],
  ['sizeMax', 'size max (px)', 1, 40, 1],
  ['rise', 'rise speed', 0, 20, 0.1],
  ['variationX', 'horizontal variation', 0, 5, 0.05],
  ['variationY', 'vertical variation', 0, 5, 0.05],
  ['burnMin', 'burn rate min', 0.02, 1, 0.01],
  ['burnMax', 'burn rate max', 0.02, 1, 0.01],
  ['count', 'particles per flame', 0, 200, 1],
  ['spawnWidth', 'spawn width (px)', 0, 60, 1],
  ['coreOpacity', 'core opacity', 0, 1, 0.01],
  ['haloOpacity', 'halo opacity', 0, 1, 0.01],
  ['haloScale', 'halo size (x core)', 1, 8, 0.1],
];
const FACE_CONTROLS = [
  ['jitter', 'position jitter (px)', 0, 60, 1],
  ['variationZ', 'depth variation', 0, 5, 0.05],
  ['distance', 'distance from face', 0, 1.5, 0.05],
];

// onView gets the key of the view setting that changed
export async function createPanel(params, onView) {
  const { GUI } = await import(DAT_GUI);
  const gui = new GUI({ width: 320 });
  const folders = [];

  const folder = (title, group, controls) => {
    const f = gui.addFolder(title);
    folders.push(f);
    for (const [key, label, ...range] of controls) {
      const control = group === 'colours' ? f.addColor(params[group], key) : f.add(params[group], key, ...range);
      control.name(label).onChange(() => {
        saveParams(params);
        if (group === 'view') onView(key);
      });
    }
    return f;
  };

  folder('Eyes', 'eyes', [...FLAME_CONTROLS, ...FACE_CONTROLS]);
  folder('Mouth', 'mouth', [...FLAME_CONTROLS, ...FACE_CONTROLS, ['openPx', 'mouth open at (px)', 0, 150, 1]]);
  folder('Hands', 'hands', [
    ...FLAME_CONTROLS,
    ['variationZ', 'depth variation', 0, 5, 0.05],
    ['wrap', 'wrap around hand', 0, 1.5, 0.05],
    ['behind', 'shift behind hand', -1, 1, 0.05],
  ]).open();
  folder('Colours (before blue boost)', 'colours', [
    ['large', 'large'],
    ['medium', 'medium'],
    ['small', 'small'],
  ]);
  folder('Hand effect', 'handEffect', [
    ['style', 'style', { 'Lit from within': 'lit', 'Spirit hand': 'spirit', 'Burning edges': 'edges', 'Clean cut': 'clean' }],
    ['strength', 'strength', 0, 1, 0.01],
    ['speed', 'flicker speed', 0, 4, 0.05],
  ]);
  folder('Hand switch', 'handSwitch', [
    ['glideMs', 'glide (ms per 300 px)', 0, 2000, 10],
    ['arc', 'arc height', -1, 1, 0.05],
    ['snapSwitches', 'snap passes the flame'],
  ]);
  folder('Snap detection (palm lengths)', 'snap', [
    ['touch', 'touch below', 0.05, 1, 0.01],
    ['apart', 'apart above', 0.1, 1.5, 0.01],
    ['curl', 'finger curl', 0, 1, 0.01],
    ['holdMs', 'hold (ms)', 0, 500, 10],
    ['windowMs', 'release within (ms)', 50, 1000, 10],
    ['cooldownMs', 'cooldown (ms)', 0, 2000, 50],
  ]);
  folder('Depth', 'depth', [
    ['hide', 'hide behind head'],
    ['hideHand', 'hide behind hands'],
    ['handBlur', 'hand edge blur', 0, 0.4, 0.01],
    ['softPx', 'depth fade (px)', 1, 60, 1],
    ['headSize', 'head size', 0.5, 1.5, 0.01],
    ['handSize', 'hand thickness', 0.5, 2, 0.01],
    ['handBias', 'keep hands in front', -2, 3, 0.05],
    ['showShapes', 'show head and hands'],
  ]);
  folder('View', 'view', [
    ['mirror', 'mirror image'],
    ['sync', 'sync picture to tracking'],
    ['holistic', 'Holistic model (slower)'],
  ]);

  const reset = () => {
    const before = { ...params.view };
    // In place, as the flames and controls hold on to these objects
    for (const [group, values] of Object.entries(DEFAULTS)) Object.assign(params[group], values);
    for (const f of folders) f.updateDisplay();
    saveParams(params);
    for (const key of Object.keys(before)) if (before[key] !== params.view[key]) onView(key);
  };
  gui.add({ reset }, 'reset').name('Reset to defaults');
}
