// Shared look for every scene: a paper tabletop, ink text, one blue, one red.
// Colour rule for the whole video: COPPER = electricity, LIGHT = photons, RED = the fact that should not be true.
import * as THREE from 'three';

export const W = 1920, H = 1080;
export const C = {
  paper: '#efe6d2', paperDark: '#d9cdb2', ink: '#262320', inkSoft: '#7d7365',
  blue: '#2c5a99', blueLight: '#7fa3d1', red: '#d5352b', copper: '#c0703a', light: '#f6c445', metal: '#b9c0c6', green: '#2e7d4f', white: '#f9f5ea', pulse: '#ff8a2a',
};

// Deterministic pseudo-random numbers, so every render of a scene is identical.
export function rng(seed = 1) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

export const clamp01 = x => Math.min(1, Math.max(0, x));
export const easeOut = x => 1 - Math.pow(1 - clamp01(x), 3);
export const easeInOut = x => { x = clamp01(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
// Progress of an event that starts at `start` seconds and lasts `dur` seconds.
export const span = (t, start, dur) => clamp01((t - start) / dur);

// Paper: soft mottling plus short fibres, drawn once on a canvas.
export function paperTexture(size = 2048, seed = 7) {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const g = c.getContext('2d'), r = rng(seed);
  g.fillStyle = C.paper; g.fillRect(0, 0, size, size);
  for (let i = 0; i < 900; i++) {
    const x = r() * size, y = r() * size, rad = 30 + r() * 170;
    const grd = g.createRadialGradient(x, y, 0, x, y, rad), dark = r() > 0.5;
    grd.addColorStop(0, dark ? 'rgba(120,100,70,0.018)' : 'rgba(255,252,240,0.03)'); grd.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = grd; g.fillRect(x - rad, y - rad, rad * 2, rad * 2);
  }
  g.lineWidth = 1;
  for (let i = 0; i < 5200; i++) {
    const x = r() * size, y = r() * size, a = r() * Math.PI, len = 4 + r() * 16;
    g.strokeStyle = r() > 0.5 ? 'rgba(90,75,50,0.07)' : 'rgba(255,255,255,0.10)';
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * len, y + Math.sin(a) * len); g.stroke();
  }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}

// Renderer, paper table, soft key light with shadows, and a camera. Units are millimetres.
export function makeStage({ fov = 30, tableSize = 4200, shadowSpan = 700 } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(W, H); renderer.setPixelRatio(1);
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;   // measured about 6x faster per frame than 4096 VSM in software, near-identical look
  renderer.toneMapping = THREE.NoToneMapping;
  document.body.appendChild(renderer.domElement);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(C.paper);
  const cam = new THREE.PerspectiveCamera(fov, W / H, 1, 8000);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xcbbd9f, 1.35));
  const sun = new THREE.DirectionalLight(0xfff4e0, 2.4); sun.position.set(-620, 520, 200); sun.castShadow = true;
  const q = (typeof window !== 'undefined' && window.__Q) || {};   // quality overrides, used for benchmarking
  const sm = q.shadowMap || 2048; sun.shadow.mapSize.set(sm, sm); sun.shadow.radius = q.radius || 9; sun.shadow.blurSamples = q.blur || 16;
  if (q.shadowType) renderer.shadowMap.type = THREE[q.shadowType];
  if (q.noShadow) renderer.shadowMap.enabled = false; sun.shadow.bias = -0.0004;
  Object.assign(sun.shadow.camera, { left: -shadowSpan, right: shadowSpan, top: shadowSpan, bottom: -shadowSpan, near: 10, far: 2400 });
  scene.add(sun);
  const tex = paperTexture();   // one sheet across the whole table, so no tile seams
  const table = new THREE.Mesh(new THREE.PlaneGeometry(tableSize, tableSize), new THREE.MeshStandardMaterial({ map: tex, roughness: 1 }));
  table.rotation.x = -Math.PI / 2; table.receiveShadow = true; scene.add(table);
  return { renderer, scene, cam, sun, table };
}

// Dark ink outline around a mesh's hard edges, for a drawn, cut-paper feel.
export function inkEdges(mesh, threshold = 30, color = C.ink, opacity = 0.55) {
  const lines = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, threshold),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
  mesh.add(lines); return lines;
}

// Flat matte "card stock" material.
export const card = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.92, metalness: 0, ...extra });

// Crisp HTML text pinned to a 3D point. Call .place(cam) every frame.
const v = new THREE.Vector3();
export function pin(html, className = 'pin') {
  const el = document.createElement('div'); el.className = className; el.innerHTML = html; document.body.appendChild(el);
  const at = new THREE.Vector3();
  return { el, at, place(cam) { v.copy(at).project(cam); el.style.left = ((v.x + 1) / 2 * W) + 'px'; el.style.top = ((1 - v.y) / 2 * H) + 'px'; } };
}

// Soft round glow that always faces the camera (for bulbs, photons, the travelling bit).
export function halo(color, size = 120) {
  const c = document.createElement('canvas'); c.width = c.height = 256; const g = c.getContext('2d');
  const grd = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  grd.addColorStop(0, color); grd.addColorStop(0.35, color + 'aa'); grd.addColorStop(1, color + '00');
  g.fillStyle = grd; g.fillRect(0, 0, 256, 256);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
  sp.scale.set(size, size, 1); return sp;
}

export const lerp = (a, b, x) => a + (b - a) * x;

// Base page styles shared by every scene.
export const CSS = `
html,body{margin:0;background:${C.paper};overflow:hidden;width:${W}px;height:${H}px}
canvas{display:block}
body{font-family:Georgia,'Times New Roman',serif;color:${C.ink}}
.pin{position:absolute;transform:translate(-50%,0);text-align:center;white-space:nowrap}
.pin b{display:block;font-size:38px;font-weight:700}
.pin i{display:block;font-style:normal;font-size:88px;line-height:1.05;color:${C.blue};font-variant-numeric:tabular-nums}
.tag{position:absolute;transform:translate(-50%,-50%);font-size:27px;color:${C.inkSoft};white-space:nowrap}
.tag.red{color:${C.red};font-weight:700;font-size:40px}
#head{position:absolute;left:110px;top:76px;font-size:78px;font-weight:700;letter-spacing:-0.5px}
#sub{position:absolute;left:110px;top:186px;font-size:46px;color:${C.red};opacity:0}
#foot{position:absolute;left:110px;bottom:54px;font-size:25px;color:${C.inkSoft}}
`;
export function installCSS() { const s = document.createElement('style'); s.textContent = CSS; document.head.appendChild(s); }
