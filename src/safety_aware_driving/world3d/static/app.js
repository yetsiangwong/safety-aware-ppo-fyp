// SafeDrive 3D: draws the Python simulation (HighwayEnv + V21) with Three.js.
// Plan coordinates (x, y, z-up) from the server map to Three.js as (x, z, -y).
import * as THREE from 'three';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';

const $ = (id) => document.getElementById(id);
const api = {
  options: () => fetch('/api/options').then((r) => r.json()),
  start: (body) => fetch('/api/start', {method: 'POST', body: JSON.stringify(body)}).then(async (r) => {
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || 'Start failed');
    return data;
  }),
  frames: (session, since) => fetch(`/api/frames?session=${session}&since=${since}`).then((r) => r.json()),
};

// ---------------------------------------------------------------- renderer
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
renderer.setPixelRatio(1);  // Integrated GPUs: keep the fill cost low.
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.3, 3000);
const hemi = new THREE.HemisphereLight(0xdbeafe, 0x4b5320, 1.0);
const sun = new THREE.DirectionalLight(0xfff4e0, 2.2);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
Object.assign(sun.shadow.camera, {left: -50, right: 50, top: 50, bottom: -50, near: 1, far: 300});
scene.add(hemi, sun, sun.target);
const headlight = new THREE.SpotLight(0xfff6d5, 0, 120, 0.42, 0.5, 1.2);
scene.add(headlight, headlight.target);

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- state
const state = {
  options: null, world: null, session: null, frames: [], done: false, error: null,
  playing: false, t: 0, speed: 1, camera: 'Chase',
  choice: {scene: 'highway', weather: 'clear', event: 'normal', guard: false, seed: 22},
};
let worldGroup = null;
let route = null;
const cars = new Map();
const lightHeads = [];
let scenery = [];
let rain = null;
let flash = 0;
let terrain = null;  // Highway corridor terrain: terrain.at(s, d).
let cityBoxes = [];  // City junction layouts (see junctionBox).

// ---------------------------------------------------------------- materials
function noiseTexture(base, spread, size = 128) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d');
  const img = g.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const v = base + (Math.random() - 0.5) * spread;
    img.data.set([v, v, v + 2, 255], i * 4);
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function windowTexture(night) {
  const c = document.createElement('canvas');
  c.width = 64; c.height = 128;
  const g = c.getContext('2d');
  g.fillStyle = night ? '#0b0f17' : '#8a99a8';
  g.fillRect(0, 0, 64, 128);
  for (let y = 4; y < 128; y += 10) {
    for (let x = 4; x < 64; x += 10) {
      const lit = Math.random() < (night ? 0.45 : 0.0);
      g.fillStyle = lit ? '#ffd98a' : (night ? '#1c2533' : '#c9dcea');
      g.fillRect(x, y, 6, 6);
    }
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(2, 4);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

const mat = (color, extra = {}) => new THREE.MeshStandardMaterial({color, roughness: 0.85, ...extra});
const marking = new THREE.MeshStandardMaterial({color: 0xf4f4f0, roughness: 0.6, emissive: 0x202020,
  polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2});

// ---------------------------------------------------------------- route geometry
class Route {
  constructor(g) {
    Object.assign(this, g);
    this.n = g.x.length;
  }
  wrap(s) {
    if (this.loop) return ((s % this.length) + this.length) % this.length;
    return Math.min(Math.max(s, 0), this.length - this.step);
  }
  at(s) {
    const i = Math.min(this.wrap(s) / this.step, this.n - 1.0001);
    const lo = Math.floor(i), t = i - lo;
    const lerp = (a) => a[lo] * (1 - t) + a[lo + 1] * t;
    return {x: lerp(this.x), y: lerp(this.y), z: lerp(this.z), h: lerp(this.heading), k: lerp(this.curvature), b: lerp(this.bank)};
  }
  point(s, d, lift = 0) {
    const p = this.at(s);
    return new THREE.Vector3(p.x - Math.sin(p.h) * d, p.z - p.b * (d - this.bank_pivot) + lift, -(p.y + Math.cos(p.h) * d));
  }
}

function ribbon(d0, d1, material, {lift = 0, lift1 = null, from = 0, to = null, step = 2, uv = 4, shadow = true, colors = null} = {}) {
  to = to ?? route.length;
  const pos = [], uvs = [], idx = [], col = [];
  let i = 0;
  for (let s = from; s <= to + 1e-6; s += step, i++) {
    const a = route.point(s, d0, lift), b = route.point(s, d1, lift1 ?? lift);
    pos.push(a.x, a.y, a.z, b.x, b.y, b.z);
    uvs.push(0, s / uv, Math.abs(d1 - d0) / uv, s / uv);
    if (colors) { const c = colors(s); col.push(c.r, c.g, c.b, c.r, c.g, c.b); }
    if (i > 0) { const k = 2 * i; idx.push(k - 2, k, k - 1, k - 1, k, k + 1); }  // Counter-clockwise from above: faces up.
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  if (colors) geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geom.setIndex(idx);
  geom.computeVertexNormals();
  const mesh = new THREE.Mesh(geom, material);
  mesh.receiveShadow = shadow;
  worldGroup.add(mesh);
  return mesh;
}

function wall(d, height, material, {from = 0, to = null, step = 4, base = 0} = {}) {
  to = to ?? route.length;
  const pos = [], idx = [];
  let i = 0;
  for (let s = from; s <= to + 1e-6; s += step, i++) {
    const a = route.point(s, d, base), b = route.point(s, d, base + height);
    pos.push(a.x, a.y, a.z, b.x, b.y, b.z);
    if (i > 0) { const k = 2 * i; idx.push(k - 2, k - 1, k, k - 1, k + 1, k); }
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setIndex(idx);
  geom.computeVertexNormals();
  const m = material.clone();
  m.side = THREE.DoubleSide;
  const mesh = new THREE.Mesh(geom, m);
  mesh.castShadow = false;
  worldGroup.add(mesh);
}

function dashes(boundaries, {length = 6, gap = 6, width = 0.15, skip = () => false, material = marking} = {}) {
  const pos = [], idx = [];
  for (const d of boundaries) {
    for (let s = 0; s < route.length - length; s += length + gap) {
      if (skip(s)) continue;
      const q = [route.point(s, d - width, 0.03), route.point(s, d + width, 0.03),
        route.point(s + length, d - width, 0.03), route.point(s + length, d + width, 0.03)];
      const k = pos.length / 3;
      q.forEach((p) => pos.push(p.x, p.y, p.z));
      idx.push(k, k + 2, k + 1, k + 1, k + 2, k + 3);
    }
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setIndex(idx);
  geom.computeVertexNormals();
  const mesh = new THREE.Mesh(geom, material);
  mesh.receiveShadow = true;
  worldGroup.add(mesh);
}

function instanced(geometry, material, transforms, {shadow = false, colors = null} = {}) {
  if (!transforms.length) return null;
  const mesh = new THREE.InstancedMesh(geometry, material, transforms.length);
  const m = new THREE.Matrix4();
  transforms.forEach((t, i) => {
    m.compose(t.position, new THREE.Quaternion().setFromEuler(new THREE.Euler(0, t.yaw || 0, 0)), t.scale || new THREE.Vector3(1, 1, 1));
    mesh.setMatrixAt(i, m);
    if (colors) mesh.setColorAt(i, colors[i]);
  });
  mesh.castShadow = shadow;
  mesh.receiveShadow = true;
  worldGroup.add(mesh);
  return mesh;
}

const rand = (() => { let seed = 7; return () => ((seed = (seed * 16807) % 2147483647) / 2147483647); })();
const yawAt = (s) => route.at(s).h;

// ---------------------------------------------------------------- world building
// Highway cross-section (d in metres, lane centres 0-12): our lanes -2..14, hard shoulder
// 14..17, median barrier at -4.1; the opposite carriageway mirrors ours about the barrier.
const W = {
  highway: {road: [-3, 17], median: [-5.2, -3], opposite: [-25.2, -5.2], oppositeLanes: [-8.2, -12.2, -16.2, -20.2]},
  city: {road: [-2.5, 14.5], median: [-4.5, -2.5], opposite: [-21, -4.5], oppositeLanes: [-6.5, -10.5, -14.5, -18.5]},
};
const EDGE = {left: 17, right: -25.2};  // Outer edges of the paved highway.
const mirror = (d) => 2 * -4.1 - d;     // Our carriageway -> the opposite one.

function buildWorld(world) {
  if (worldGroup) { scene.remove(worldGroup); worldGroup.traverse((o) => o.geometry && o.geometry.dispose()); }
  for (const car of cars.values()) scene.remove(car);
  cars.clear();
  lightHeads.length = 0;
  scenery = [];
  terrain = null;
  cityBoxes = [];
  worldGroup = new THREE.Group();
  scene.add(worldGroup);
  route = new Route(world.geometry);
  const kind = route.kind;
  const wet = world.grip < 0.6;
  const night = world.weather === 'night_rain';
  const asphalt = mat(wet ? 0x2b3036 : 0x464b52, {map: noiseTexture(wet ? 70 : 95, 30), roughness: wet ? 0.32 : 0.92, metalness: wet ? 0.25 : 0});
  const concrete = mat(0xb9b6ad);
  if (kind === 'highway') setupTerrain();
  camera.far = kind === 'highway' ? 1800 : 3000;
  camera.updateProjectionMatrix();

  // Flat land to the horizon; the highway corridor has its own 1.4 km wide terrain.
  const land = new THREE.Mesh(new THREE.PlaneGeometry(30000, 30000), mat(kind === 'city' ? 0x6f7275 : 0x4f7a33));
  land.rotation.x = -Math.PI / 2;
  land.position.y = Math.min(...route.z) - (kind === 'city' ? 4 : 30);  // Highway: only seen beyond the fog.
  land.receiveShadow = true;
  worldGroup.add(land);

  if (kind === 'highway') buildHighway(asphalt, concrete, night);
  else buildCity(asphalt, concrete, night);
  setWeather(world);
  buildScenery(world);
}

// Strip whose edges and heights vary along s: f(s) -> {d0, d1, lift0, lift1} or null.
function band(from, to, f, material, step = 2) {
  const pos = [], idx = [];
  let k = 0, joined = false;
  for (let s = from; s <= to + 1e-6; s += step) {
    const q = f(s);
    if (!q) { joined = false; continue; }
    const a = route.point(s, q.d0, q.lift0 ?? 0), b = route.point(s, q.d1, q.lift1 ?? q.lift0 ?? 0);
    pos.push(a.x, a.y, a.z, b.x, b.y, b.z);
    if (joined) idx.push(k - 2, k, k - 1, k - 1, k, k + 1);
    k += 2;
    joined = true;
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.setIndex(idx);
  geom.computeVertexNormals();
  const mesh = new THREE.Mesh(geom, material);
  mesh.receiveShadow = true;
  worldGroup.add(mesh);
}

function buildHighway(asphalt, concrete, night) {
  const cfg = W.highway;
  ribbon(cfg.road[0], cfg.road[1], asphalt);
  ribbon(cfg.opposite[0], cfg.opposite[1], asphalt);
  ribbon(cfg.median[0], cfg.median[1], concrete, {lift: 0.01});
  // New Jersey concrete barrier in the median.
  ribbon(-4.75, -4.35, concrete, {lift: 0.01, lift1: 0.85});
  ribbon(-4.35, -3.85, concrete, {lift: 0.85});
  ribbon(-3.85, -3.45, concrete, {lift: 0.85, lift1: 0.01});
  dashes([2, 6, 10], {length: 6, gap: 12});
  dashes([-10.2, -14.2, -18.2], {length: 6, gap: 12});
  for (const d of [-2, 14, -6.2, -22.2]) ribbon(d - 0.1, d + 0.1, marking, {lift: 0.03});  // Edge lines.
  buildTerrain();
  buildInterchange(asphalt, concrete);
  for (const s of route.features.bridges) buildBridge(s, asphalt, concrete);
  buildGuardrails();
  buildVegetation();
  buildPoles(-4.1, 50, night);
  buildGantries();
  buildRoadsideSigns();
}

// ---------------------------------------------------------------- highway terrain
// Natural hills come from the same waves as the Python route. Beside the road: a concrete
// monsoon drain, then cut slopes (1:1.5) or fill slopes (1:2) until the slope meets the
// natural ground. Land around the interchange is graded level with the road.
function setupTerrain() {
  const waves = route.terrain_waves;
  const natural = (x, y) => {
    let h = 0;
    for (const [a, lx, ly, px, py] of waves) h += a * Math.sin(2 * Math.PI * x / lx + px) * Math.cos(2 * Math.PI * y / ly + py);
    return h;
  };
  const base = route.z.reduce((a, b) => a + b, 0) / route.z.length - 1;
  const sI = route.features.interchange;
  terrain = {
    base,
    at(s, d) {
      const edge = d > 0 ? EDGE.left : EDGE.right, dist = Math.abs(d - edge);
      const p = route.at(s);
      const x = p.x - Math.sin(p.h) * d, y = p.y + Math.cos(p.h) * d;
      const road = p.z - p.b * (edge - route.bank_pivot);
      const graded = 1 - THREE.MathUtils.smoothstep(Math.abs(s - sI), 520, 700);
      const ground = natural(x, y) * (1 - graded) + road * graded;
      let h, kind;
      if (dist <= 1.2) {
        h = road - 0.35 * Math.sin(Math.PI * dist / 1.2);
        kind = 'drain';
      } else {
        const e = dist - 1.2;
        h = road + THREE.MathUtils.clamp(ground - road, -e / 2, e / 1.5);
        kind = Math.abs(h - ground) < 0.4 ? 'land' : h > road ? 'cut' : 'fill';
      }
      const fade = THREE.MathUtils.smoothstep(dist, 330, 650);
      return {x, y: h * (1 - fade) + base * fade, z: -y, kind: fade > 0.5 ? 'land' : kind};
    },
  };
}

function buildTerrain() {
  const dists = [0, 0.6, 1.2, 3, 6, 10, 15, 22, 32, 45, 62, 85, 115, 150, 200, 260, 330, 410, 500, 650, 850, 1100, 1400];
  const palette = {drain: 0xd9d7cf, cut: 0xb59a5e, fill: 0x93c45a, land: 0x86b84f};
  const material = mat(0xffffff, {vertexColors: true, map: noiseTexture(150, 50)});
  for (const side of [1, -1]) {
    const ds = side > 0 ? dists.map((e) => EDGE.left + e) : dists.map((e) => EDGE.right - e).reverse();
    const nc = ds.length, pos = [], col = [], uvs = [], idx = [];
    let row = 0;
    for (let s = 0; s <= route.length + 1e-6; s += 8, row++) {
      const k = route.at(s).k;
      for (const d0 of ds) {
        // On the inside of a bend, stop short of the centre of curvature so rows never fold.
        const d = Math.sign(d0) === Math.sign(k) && Math.abs(k) > 1e-6 ? Math.sign(d0) * Math.min(Math.abs(d0), 0.85 / Math.abs(k)) : d0;
        const t = terrain.at(s, d);
        pos.push(t.x, t.y, t.z);
        uvs.push(t.x / 10, t.z / 10);
        const c = new THREE.Color(palette[t.kind]).offsetHSL(0, 0, (rand() - 0.5) * 0.06);
        col.push(c.r, c.g, c.b);
      }
      if (row > 0) {
        for (let j = 0; j < nc - 1; j++) {
          const a0 = (row - 1) * nc + j, a1 = row * nc + j;
          idx.push(a0, a1, a0 + 1, a0 + 1, a1, a1 + 1);
        }
      }
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geom.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geom.setIndex(idx);
    geom.computeVertexNormals();
    const mesh = new THREE.Mesh(geom, material);
    mesh.receiveShadow = true;
    worldGroup.add(mesh);
  }
}

// ---------------------------------------------------------------- bridges and interchange
const earth = () => mat(0x93c45a, {map: noiseTexture(150, 50), side: THREE.DoubleSide});

function quad(a, b, c, d, material) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute([a, b, c, d].flatMap((p) => [p.x, p.y, p.z]), 3));
  geom.setIndex([0, 2, 1, 1, 2, 3]);
  geom.computeVertexNormals();
  const mesh = new THREE.Mesh(geom, material);
  mesh.receiveShadow = true;
  worldGroup.add(mesh);
}

// Overpass carrying a local road across the expressway, with piers and earth approaches.
function buildBridge(s, asphalt, concrete, {span = [-80, 72], piers = [-4.1, 19.6, -27.8]} = {}) {
  const p0 = route.at(s), top = p0.z + 7.2, yaw = p0.h + Math.PI / 2;
  const [a, b] = span, len = b - a, centre = route.point(s, (a + b) / 2);
  const box = (w, h, depth, at, y) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, depth), concrete);
    m.position.set(at.x, y, at.z);
    m.rotation.y = yaw;
    m.castShadow = m.receiveShadow = true;
    worldGroup.add(m);
  };
  box(len, 1.3, 11, centre, top - 0.65);
  for (const side of [-5.35, 5.35]) box(len, 1, 0.3, route.point(s + side, (a + b) / 2), top + 0.5);
  const deckTop = asphalt.clone();
  deckTop.side = THREE.DoubleSide;
  const at = (ss, d, y) => { const p = route.point(ss, d); return new THREE.Vector3(p.x, y, p.z); };
  quad(at(s - 5, a, top + 0.02), at(s + 5, a, top + 0.02), at(s - 5, b, top + 0.02), at(s + 5, b, top + 0.02), deckTop);
  for (const d of piers) {
    for (const ds of [-3, 3]) {
      const floor = d > EDGE.right && d < EDGE.left ? route.point(s + ds, d).y : terrain.at(s + ds, d).y;
      const h = top - 1.3 - floor, p = route.point(s + ds, d);
      const pier = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.55, h, 10), concrete);
      pier.position.set(p.x, floor + h / 2, p.z);
      worldGroup.add(pier);
    }
  }
  // Approaches: the local road slopes down to the land on embankments with 1:1.8 sides.
  const grass = earth();
  for (const end of [a, b]) {
    const dir = Math.sign(end), far = end + dir * 75, low = terrain.at(s, far).y + 0.2;
    const ground = terrain.at(s, end).y;
    box(2, Math.max(top - ground, 0.5), 11, route.point(s, end + dir), (top + ground) / 2);  // Abutment.
    quad(at(s - 5, end, top + 0.02), at(s + 5, end, top + 0.02), at(s - 5, far, low), at(s + 5, far, low), deckTop);
    for (const edge of [-5.5, 5.5]) {
      const pos = [], idx = [];
      for (let i = 0; i <= 8; i++) {
        const d = end + (far - end) * i / 8, y = top + (low - top) * i / 8;
        const g = terrain.at(s + edge, d).y, out = Math.sign(edge) * 1.8 * Math.max(y - g, 0);
        const p = at(s + edge, d, y), q = at(s + edge + out, d, terrain.at(s + edge + out, d).y);
        pos.push(p.x, p.y, p.z, q.x, q.y, q.z);
        if (i > 0) { const k = 2 * i; idx.push(k - 2, k, k - 1, k - 1, k, k + 1); }
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geom.setIndex(idx);
      geom.computeVertexNormals();
      worldGroup.add(new THREE.Mesh(geom, grass));
    }
  }
}

// Slip road of a diamond interchange, in road coordinates of our carriageway. q runs from
// the far end (taper) to the overpass: 70 m taper, 150 m parallel lane, then the ramp
// curves away and climbs on an embankment to the local road on the overpass.
function rampProfile(s, sI, top) {
  const a = Math.abs(s - sI), q = 460 - a, full = 460 - 5.6;
  if (q < 0 || a < 5.6) return null;
  if (q < 70) return {d0: EDGE.left, d1: EDGE.left + 1.5 * q / 70, lift: 0, c: null};
  if (q < 220) return {d0: EDGE.left, d1: EDGE.left + 1.5, lift: 0, c: null};
  const v = (q - 220) / (full - 220), c = 16.25 + 86 * v * v;
  const lift = THREE.MathUtils.smoothstep(v, 0.1, 1) * (top - route.at(s).z);
  return {d0: Math.max(EDGE.left, c - 2.75), d1: c + 3.25, lift, c};
}

function buildInterchange(asphalt, concrete) {
  const sI = route.features.interchange, top = route.at(sI).z + 7.2;
  const grass = earth();
  const flip = (q) => q && {d0: mirror(q.d1), d1: mirror(q.d0), lift: q.lift, c: q.c == null ? null : mirror(q.c)};
  // Our exit comes before the overpass and our entry after it; the other carriageway mirrors both.
  for (const side of [1, -1]) {
    const prof = (s) => (side > 0 ? rampProfile(s, sI, top) : flip(rampProfile(s, sI, top)));
    for (const [from, to] of [[sI - 460, sI - 5.6], [sI + 5.6, sI + 460]]) {
      band(from, to, (s) => { const q = prof(s); return q && {d0: q.d0, d1: q.d1, lift0: q.lift + 0.02}; }, asphalt);
      band(from, to, (s) => {  // Outer embankment.
        const q = prof(s);
        if (!q || q.lift < 0.2) return null;
        return side > 0 ? {d0: q.d1, d1: q.d1 + 1.8 * q.lift, lift0: q.lift, lift1: 0}
          : {d0: q.d0 - 1.8 * q.lift, d1: q.d0, lift0: 0, lift1: q.lift};
      }, grass);
      band(from, to, (s) => {  // Inner embankment, towards the expressway.
        const q = prof(s);
        if (!q || q.lift < 0.2) return null;
        if (side > 0) {
          const d0 = Math.max(EDGE.left + 0.3, q.d0 - 1.8 * q.lift);
          return d0 < q.d0 ? {d0, d1: q.d0, lift0: 0, lift1: q.lift} : null;
        }
        const d1 = Math.min(EDGE.right - 0.3, q.d1 + 1.8 * q.lift);
        return d1 > q.d1 ? {d0: q.d1, d1, lift0: q.lift, lift1: 0} : null;
      }, grass);
      for (const off of [-2.25, 2.25]) {
        band(from, to, (s) => {
          const q = prof(s);
          return q && q.c != null ? {d0: q.c + off - 0.1, d1: q.c + off + 0.1, lift0: q.lift + 0.06} : null;
        }, marking);
      }
    }
  }
  buildBridge(sI, asphalt, concrete, {span: [-120, 112], piers: [-4.1, 19.6, -27.8, 58, -66]});
  addSign(sI - 160, 20, signTexture([`KELUAR ${route.features.exit_number}`, 'Nilai  ↖']), 3.2, 1, 2.2);
  addSign(sI + 160, mirror(20), signTexture([`KELUAR ${route.features.exit_number}`, 'Seremban  ↖']), 3.2, 1, 2.2, true);
}

// ---------------------------------------------------------------- roadside
function buildGuardrails() {
  const steel = mat(0xc9ced4, {metalness: 0.6, roughness: 0.4});
  const sI = route.features.interchange;
  const spans = [[0, sI - 470], [sI + 470, route.length]];  // Open where the slip roads leave.
  const posts = [];
  for (const d of [EDGE.left - 0.1, EDGE.right + 0.1]) {
    for (const [from, to] of spans) {
      wall(d, 0.32, steel, {from, to, base: 0.45});
      for (let s = from; s < to; s += 4) posts.push({position: route.point(s, d + Math.sign(d) * 0.15, 0.4), yaw: yawAt(s)});
    }
  }
  instanced(new THREE.BoxGeometry(0.15, 0.8, 0.15), steel, posts);
}

function frondGeometry() {
  // Oil palm crown: nine drooping fronds.
  const pos = [];
  for (let i = 0; i < 9; i++) {
    const a = (i / 9) * Math.PI * 2 + (i % 2) * 0.2;
    const u = [Math.cos(a), Math.sin(a)], v = [-Math.sin(a), Math.cos(a)];
    const p = (r, y, w) => [u[0] * r + v[0] * w, y, u[1] * r + v[1] * w];
    pos.push(...p(0, 0.2, 0), ...p(1.7, 0.7, 0.5), ...p(1.7, 0.7, -0.5));
    pos.push(...p(1.7, 0.7, 0.5), ...p(3.7, -0.9, 0), ...p(1.7, 0.7, -0.5));
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geom.computeVertexNormals();
  return geom;
}

// Oil palm estates in rows and patches of jungle on the land beside the corridor.
// Instances are grouped per kilometre so the renderer can skip what is out of view.
function buildVegetation() {
  const sI = route.features.interchange;
  const chunks = new Map();
  const chunk = (s) => {
    const key = Math.floor(s / 1000);
    if (!chunks.has(key)) chunks.set(key, {trunks: [], crowns: [], trees: [], colors: []});
    return chunks.get(key);
  };
  const blocked = (s, d) => route.features.bridges.some((b) => Math.abs(s - b) < 24)
    || (Math.abs(s - sI) < 560 && Math.abs(d) < 160);
  for (let s0 = 0; s0 < route.length; s0 += 320) {
    for (const side of [1, -1]) {
      const pick = rand();
      const edge = side > 0 ? EDGE.left : EDGE.right;
      if (pick < 0.55) {
        for (let s = s0, row = 0; s < s0 + 320; s += 9.5, row++) {
          for (let e = 30 + (row % 2) * 4.75; e < 130; e += 9.5) {
            const d = edge + side * e;
            if (blocked(s, d)) continue;
            const t = terrain.at(s, d);
            if (t.kind !== 'land') continue;
            const h = 4.5 + rand() * 3.5, c = chunk(s), k = 0.85 + rand() * 0.3;
            c.trunks.push({position: new THREE.Vector3(t.x, t.y + h / 2, t.z), scale: new THREE.Vector3(1, h, 1)});
            c.crowns.push({position: new THREE.Vector3(t.x, t.y + h, t.z), yaw: rand() * 6.3, scale: new THREE.Vector3(k, k, k)});
          }
        }
      } else if (pick < 0.85) {
        for (let s = s0; s < s0 + 320; s += 13) {
          for (let e = 24; e < 220; e += 13) {
            const ss = s + (rand() - 0.5) * 9, d = edge + side * (e + (rand() - 0.5) * 9);
            if (blocked(ss, d)) continue;
            const t = terrain.at(ss, d);
            if (t.kind !== 'land') continue;
            const r = 3.5 + rand() * 3.5, c = chunk(ss);
            c.trees.push({position: new THREE.Vector3(t.x, t.y + r * 0.8, t.z), yaw: rand() * 6.3, scale: new THREE.Vector3(r, r * 0.85, r)});
            c.colors.push(new THREE.Color().setHSL(0.26 + rand() * 0.07, 0.5, 0.17 + rand() * 0.08));
          }
        }
      }
    }
  }
  const trunk = new THREE.CylinderGeometry(0.3, 0.42, 1, 6, 1, true), crown = frondGeometry();
  const tree = new THREE.IcosahedronGeometry(1, 0);
  const trunkMat = mat(0x5c4a36), frondMat = mat(0x3f7a2c, {side: THREE.DoubleSide}), treeMat = mat(0xffffff, {flatShading: true});
  for (const c of chunks.values()) {
    instanced(trunk, trunkMat, c.trunks);
    instanced(crown, frondMat, c.crowns);
    instanced(tree, treeMat, c.trees, {colors: c.colors});
  }
}

function buildPoles(d, spacing, night, skip = () => false) {
  const poles = [], heads = [];
  for (let s = 10; s < route.length; s += spacing) {
    if (skip(s)) continue;
    const p = route.point(s, d);
    poles.push({position: p.clone().add(new THREE.Vector3(0, 5, 0))});
    heads.push({position: p.clone().add(new THREE.Vector3(0, 10, 0)), yaw: yawAt(s)});
  }
  instanced(new THREE.CylinderGeometry(0.12, 0.16, 10, 6), mat(0x9aa3ab, {metalness: 0.5}), poles, {shadow: false});
  instanced(new THREE.BoxGeometry(1.2, 0.25, 5), new THREE.MeshStandardMaterial({color: 0xdddddd,
    emissive: night ? 0xffe2a8 : 0x000000, emissiveIntensity: night ? 2 : 0}), heads, {shadow: false});
}

function signTexture(lines) {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 160;
  const g = c.getContext('2d');
  g.fillStyle = '#0d6b3a'; g.fillRect(0, 0, 512, 160);
  g.strokeStyle = '#fff'; g.lineWidth = 6; g.strokeRect(8, 8, 496, 144);
  g.fillStyle = '#fff'; g.font = 'bold 40px Segoe UI, Arial';
  lines.forEach((t, i) => g.fillText(t, 28, 64 + i * 56));
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function speedLimitTexture(limit) {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  g.fillStyle = '#fff'; g.beginPath(); g.arc(64, 64, 62, 0, Math.PI * 2); g.fill();
  g.strokeStyle = '#d61f1f'; g.lineWidth = 14; g.beginPath(); g.arc(64, 64, 54, 0, Math.PI * 2); g.stroke();
  g.fillStyle = '#111'; g.font = 'bold 46px Segoe UI, Arial'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(String(limit), 64, 67);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// Sign on a post beside the road, facing the traffic it is for.
function addSign(s, d, texture, w, h, height, opposite = false, round = false) {
  const p = route.point(s, d), floor = terrain && (d >= EDGE.left || d <= EDGE.right) ? terrain.at(s, d).y : p.y;
  const post = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, height), mat(0x9aa3ab, {metalness: 0.5}));
  post.position.set(p.x, floor + height / 2, p.z);
  const face = new THREE.Mesh(round ? new THREE.CircleGeometry(w / 2, 24) : new THREE.PlaneGeometry(w, h),
    new THREE.MeshStandardMaterial({map: texture, side: THREE.DoubleSide, transparent: round}));
  face.position.set(p.x, floor + height + h / 2, p.z);
  face.rotation.y = yawAt(s) - Math.PI / 2 + (opposite ? Math.PI : 0);
  worldGroup.add(post, face);
}

function buildRoadsideSigns() {
  for (let s = 500, km = 286; s < route.length; s += 1000, km++) {
    addSign(s, 18.4, signTexture([`KM ${km}`]), 1.2, 0.38, 1.1);
  }
  for (let s = 1000; s < route.length; s += 2500) addSign(s, 18.8, speedLimitTexture(110), 1.3, 1.3, 2.1, false, true);
}

function buildGantries() {
  const sI = route.features.interchange, exit = route.features.exit_number;
  const signs = [
    [600, ['Seremban  46 km', 'Kuala Lumpur  84 km']],
    [sI - 1460, [`KELUAR ${exit}   1 km`, 'Nilai · Putrajaya']],
    [sI - 960, [`KELUAR ${exit}   500 m`, 'Nilai · Putrajaya']],
    [5300, ['Seremban  41 km', 'Kuala Lumpur  79 km']],
    [8000, ['Seremban  38 km', 'Kuala Lumpur  76 km']],
  ];
  const steel = mat(0x8f99a3, {metalness: 0.6});
  for (const [s, lines] of signs) {
    const yaw = yawAt(s);
    for (const d of [-3.6, 17.6]) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.25, 7.5), steel);
      post.position.copy(route.point(s, d, 3.75));
      worldGroup.add(post);
    }
    const board = new THREE.Mesh(new THREE.PlaneGeometry(12, 3.8),
      new THREE.MeshStandardMaterial({map: signTexture(lines), side: THREE.DoubleSide}));
    board.position.copy(route.point(s, 7, 7.2));
    board.rotation.set(0, yaw - Math.PI / 2, 0);
    const beam = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.4, 21.5), steel);
    beam.position.copy(route.point(s, 7, 7.3));
    beam.rotation.set(0, yaw, 0);
    worldGroup.add(board, beam);
  }
}

// ---------------------------------------------------------------- city junctions
// Every junction is a real crossroads in plan coordinates: four arms around a box. Two arms
// carry the simulated route (where the AI car comes from and goes to); the other arms are
// drawn as streets of their own, so at a turn the avenue still carries on straight ahead.
// The route turns all four lanes together (HighwayEnv keeps four lanes), so a turn box is
// as wide as the turning radius and its corners are rounded kerb islands.
const AVENUE = {half: 17.75, walk: 23.5, median: 1, dashes: [5.5, 9.5, 13.5], lane: 7.5, turnLane: 15.5};
const SIDE_ROAD = {half: 7.75, walk: 11.5, median: 0, dashes: [3.75], lane: 4, turnLane: 5.75};
const CENTRE_D = -3.5;  // Route offset of the avenue's median centre.
const P2 = {
  add: (p, q, k = 1) => ({x: p.x + q.x * k, y: p.y + q.y * k}),
  left: (a) => ({x: -a.y, y: a.x}),
  at: (o, a, u, v) => ({x: o.x + a.x * u - a.y * v, y: o.y + a.y * u + a.x * v}),  // u along a, v to its left.
  three: (p, h = 0) => new THREE.Vector3(p.x, h, -p.y),
};

function routePlan(s, d) {
  const p = route.at(s);
  return {x: p.x - Math.sin(p.h) * d, y: p.y + Math.cos(p.h) * d, h: p.h};
}

function junctionBox(j) {
  const sIn = j.stop_s + 6, sOut = j.exit_s - 4;  // Where the route enters and leaves the box.
  const a = routePlan(sIn, CENTRE_D), b = routePlan(sOut, CENTRE_D);
  const f = {x: Math.cos(a.h), y: Math.sin(a.h)}, l = P2.left(f);
  if (!j.turn) {
    const P = routePlan((sIn + sOut) / 2, CENTRE_D);
    const along = (sOut - sIn) / 2;
    return {P, f, l, sIn, sOut, arms: [
      {a: {x: -f.x, y: -f.y}, start: along, road: AVENUE, phase: 0, route: true},
      {a: f, start: along, road: AVENUE, phase: 0, route: true},
      {a: l, start: AVENUE.half, road: SIDE_ROAD, phase: 1, route: false},
      {a: {x: -l.x, y: -l.y}, start: AVENUE.half, road: SIDE_ROAD, phase: 1, route: false},
    ]};
  }
  // Turn: the box centre is where the approach and exit centre lines meet.
  const g = {x: Math.cos(b.h), y: Math.sin(b.h)};
  const dx = b.x - a.x, dy = b.y - a.y, det = -f.x * g.y + g.x * f.y;
  const B = (-dx * g.y + g.x * dy) / det;
  const P = P2.add(a, f, B), exit = j.turn > 0 ? l : {x: -l.x, y: -l.y};
  return {P, f, l, sIn, sOut, B, arms: [
    {a: {x: -f.x, y: -f.y}, start: B, road: AVENUE, phase: 0, route: true},
    {a: f, start: B, road: AVENUE, phase: 0, route: false, name: 'straight'},
    {a: exit, start: B, road: AVENUE, phase: 1, route: true},
    {a: {x: -exit.x, y: -exit.y}, start: B, road: AVENUE, phase: 1, route: false, name: 'far'},
  ]};
}

// Flat plan-space geometry: quads [p0, p1, p2, p3] counter-clockwise, or triangle fans.
function planMesh(quads, h, material, fans = []) {
  const pos = [];
  for (const q of quads) for (const i of [0, 1, 2, 0, 2, 3]) pos.push(q[i].x, h, -q[i].y);
  for (const fan of fans) for (let i = 1; i < fan.length - 1; i++) for (const p of [fan[0], fan[i], fan[i + 1]]) pos.push(p.x, h, -p.y);
  if (!pos.length) return;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  const uv = [];
  for (let i = 0; i < pos.length; i += 3) uv.push(pos[i] / 4, pos[i + 2] / 4);
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geom.computeVertexNormals();
  const mesh = new THREE.Mesh(geom, material);
  mesh.receiveShadow = true;
  worldGroup.add(mesh);
}

const rect = (o, a, u0, u1, v0, v1) => [P2.at(o, a, u0, v0), P2.at(o, a, u1, v0), P2.at(o, a, u1, v1), P2.at(o, a, u0, v1)];

function buildCity(asphalt, concrete, night) {
  const cfg = W.city;
  const two = (m) => { const c = m.clone(); c.side = THREE.DoubleSide; return c; };
  const M = {
    asphalt: two(asphalt), pavement: two(mat(0xa8a399, {map: noiseTexture(170, 25)})),
    lot: two(mat(0x6f7275)), median: two(mat(0x7c9a5a)), paint: two(marking),
  };
  const boxes = route.junctions.map(junctionBox);
  // Route segments between junction boxes: avenue, median, sidewalks, lots.
  const segments = [];
  let start = 0;
  for (const box of boxes) { segments.push([start, box.sIn]); start = box.sOut; }
  segments.push([start, route.length]);
  for (const [a, b] of segments) {
    if (b - a < 4) continue;
    ribbon(cfg.road[0], cfg.road[1], asphalt, {from: a, to: b});
    ribbon(cfg.opposite[0], cfg.opposite[1], asphalt, {from: a, to: b});
    ribbon(cfg.median[0], cfg.median[1], M.median, {lift: 0.18, from: a + 7, to: b - 7});
    ribbon(cfg.median[0], cfg.median[1], asphalt, {from: a, to: b});
    ribbon(14.5, 20, M.pavement, {lift: 0.15, from: a, to: b});
    ribbon(-26.5, -21, M.pavement, {lift: 0.15, from: a, to: b});
    ribbon(20, 70, M.lot, {lift: 0.05, from: a, to: b, step: 6});
    ribbon(-80, -26.5, M.lot, {lift: 0.05, from: a, to: b, step: 6});
  }
  const inBox = (s, margin = 0) => boxes.some((x) => s > x.sIn - 9 - margin && s < x.sOut + 9 + margin);
  dashes([2, 6, 10], {skip: (s) => inBox(s)});
  dashes([-10.5, -14.5, -18.5], {skip: (s) => inBox(s)});

  const paint = [], pavementFans = [], blocks = [];
  boxes.forEach((box, index) => {
    const {P} = box;
    if (box.B) {
      // Turn box: square of asphalt, rounded kerb islands at the four corners,
      // and dashed guide lines for the turning lanes.
      planMesh([rect(P, box.f, -box.B, box.B, -box.B, box.B)], 0.005, M.asphalt);
      const r = box.B - AVENUE.half;
      for (const sx of [1, -1]) for (const sy of [1, -1]) {
        const corner = P2.add(P2.add(P, box.f, sx * box.B), box.l, sy * box.B);
        const fan = [corner];
        for (let i = 0; i <= 10; i++) {
          const t = (i / 10) * Math.PI / 2;
          fan.push(P2.add(P2.add(corner, box.f, -sx * r * Math.cos(t)), box.l, -sy * r * Math.sin(t)));
        }
        pavementFans.push(fan);
      }
      dashes([2, 6, 10], {length: 2, gap: 4, skip: (s) => s < box.sIn || s > box.sOut - 2});
    } else {
      ribbon(W.city.opposite[0], W.city.road[1], asphalt, {from: box.sIn, to: box.sOut});  // Straight-on box.
    }
    for (const arm of box.arms) {
      const R = arm.road, s0 = arm.start, o = P;
      const at = (u, v) => P2.at(o, arm.a, u, v);
      // Zebra crossing over the whole road, stop line across the inbound half
      // (traffic keeps left, so inbound lanes are on the arm's right: v < 0).
      for (let v = -R.half + 0.6; v < R.half - 0.6; v += 1.4) paint.push(rect(o, arm.a, s0 + 1.4, s0 + 5.4, v, v + 0.7));
      paint.push(rect(o, arm.a, s0 + 6, s0 + 6.4, -R.half + 0.3, -R.median - 0.2));
      // Signals: kerb and (on avenues) median, facing inbound drivers.
      const facing = Math.atan2(arm.a.y, arm.a.x);
      addSignalAt(index, at(s0 + 6.8, -R.half - 1.2), facing, arm.phase === 1, night);
      if (R.median) addSignalAt(index, at(s0 + 6.8, -R.median - 0.4), facing, arm.phase === 1, night);
      if (arm.route) continue;
      // A street of its own, 130 m long, with lots and buildings.
      const end = s0 + 130;
      planMesh([rect(o, arm.a, s0, end, -R.half, R.half)], 0.004, M.asphalt);
      if (R.median) planMesh([rect(o, arm.a, s0 + 7, end, -R.median, R.median)], 0.18, M.median);
      else paint.push(rect(o, arm.a, s0 + 6, end, -0.1, 0.1));
      for (const v of R.dashes) for (let u = s0 + 9; u < end - 3; u += 9) {
        paint.push(rect(o, arm.a, u, u + 3, v - 0.12, v + 0.12), rect(o, arm.a, u, u + 3, -v - 0.12, -v + 0.12));
      }
      planMesh([rect(o, arm.a, s0, end, R.half, R.walk), rect(o, arm.a, s0, end, -R.walk, -R.half)], 0.15, M.pavement);
      planMesh([rect(o, arm.a, s0, end, R.walk, R.walk + 50), rect(o, arm.a, s0, end, -R.walk - 50, -R.walk)], 0.05, M.lot);
      for (const side of [1, -1]) {
        // Start clear of the corner buildings that line the route itself.
        for (let u = Math.max(s0 + 12, 64); u < end - 12; ) {
          const width = 12 + rand() * 14, tall = rand() < 0.25, depth = 12 + rand() * 12;
          const height = tall ? 26 + rand() * 50 : 8 + rand() * 6;
          const v = side * (R.walk + 2 + depth / 2);
          const p = at(u + width / 2, v);
          blocks.push({position: P2.three(p, height / 2), yaw: facing, scale: new THREE.Vector3(width - 1.5, height, depth)});
          u += width;
        }
      }
    }
  });
  planMesh(paint, 0.04, M.paint);
  planMesh([], 0.15, M.pavement, pavementFans);
  buildBuildings(segments, night, blocks);
  buildPoles(16, 35, night, (s) => inBox(s, 2));
  buildPoles(-22, 35, night, (s) => inBox(s, 2));
  cityBoxes = boxes;
}

// Traffic signal on a post at a plan point; the lamps face the given plan direction.
function addSignalAt(index, p, facing, cross, night) {
  const g = new THREE.Group();
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.12, 5.2), mat(0x3c4249, {metalness: 0.4}));
  pole.position.copy(P2.three(p, 2.6));
  const housing = new THREE.Group();
  housing.position.copy(P2.three(p, 4.4));
  housing.add(new THREE.Mesh(new THREE.BoxGeometry(0.45, 1.3, 0.45), mat(0x15171a)));
  const lamps = {};
  [['R', 0.4, 0xff2b2b], ['A', 0, 0xffb020], ['G', -0.4, 0x22dd55]].forEach(([k, y, color]) => {
    const m = new THREE.MeshStandardMaterial({color: 0x222222, emissive: color, emissiveIntensity: 0});
    const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.15, 10, 8), m);
    lamp.position.set(0.24, y, 0);
    housing.add(lamp);
    lamps[k] = m;
  });
  housing.rotation.y = facing;  // Local +x (the lamps) turns to plan direction `facing`.
  g.add(pole, housing);
  worldGroup.add(g);
  lightHeads.push({index, cross, lamps});
}

function buildBuildings(segments, night, extra = []) {
  const day = windowTexture(false), dark = windowTexture(true);
  const material = new THREE.MeshStandardMaterial({map: night ? dark : day, roughness: 0.7,
    emissiveMap: night ? dark : null, emissive: night ? 0xffffff : 0x000000, emissiveIntensity: night ? 0.9 : 0});
  const blocks = [];
  const palette = [0xe8d8b8, 0xd7c4a3, 0xc9d3dc, 0xb7c6b0, 0xe4c7c0, 0xd9d9d9, 0xa9b8c9, 0xf0e2c6];
  for (const [a, b] of segments) {
    for (const side of [1, -1]) {
      for (let s = a + 4; s < b - 10; ) {
        const width = 12 + rand() * 16;
        const tall = rand() < 0.3;
        const height = tall ? 28 + rand() * 60 : 9 + rand() * 6;
        const depth = 12 + rand() * 12;
        const d = side > 0 ? 22 + depth / 2 + (tall ? 12 : 0) : -28.5 - depth / 2 - (tall ? 12 : 0);
        const p = route.point(s + width / 2, d, 0);
        blocks.push({position: p.add(new THREE.Vector3(0, height / 2, 0)), yaw: yawAt(s + width / 2),
          scale: new THREE.Vector3(width - 1.5, height, depth)});
        s += width;
      }
    }
  }
  blocks.push(...extra);
  const colors = blocks.map(() => new THREE.Color(palette[Math.floor(rand() * palette.length)]));
  instanced(new THREE.BoxGeometry(1, 1, 1), material, blocks, {colors});
}

// ---------------------------------------------------------------- weather
const SKY = {  // [horizon, zenith]
  clear: [0xcfe2ee, 0x4a8bd0], monsoon: [0x6b747d, 0x3a424a], haze: [0xc2b393, 0x9a8d70], night_rain: [0x0d141d, 0x020407],
};
const skyUniforms = {horizon: {value: new THREE.Color()}, zenith: {value: new THREE.Color()}};
const sky = new THREE.Mesh(new THREE.SphereGeometry(1500, 32, 16), new THREE.ShaderMaterial({
  uniforms: skyUniforms, side: THREE.BackSide, depthWrite: false, fog: false,
  vertexShader: 'varying vec3 vDir; void main() { vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: `uniform vec3 horizon; uniform vec3 zenith; varying vec3 vDir;
    void main() { gl_FragColor = vec4(mix(horizon, zenith, pow(clamp(vDir.y * 2.2, 0.0, 1.0), 0.6)), 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
}));
sky.renderOrder = -1;
scene.add(sky);

function setWeather(world) {
  const [horizon, zenith] = SKY[world.weather];
  const color = new THREE.Color(horizon);
  skyUniforms.horizon.value.set(horizon);
  skyUniforms.zenith.value.set(zenith);
  scene.background = color;
  const density = world.weather === 'clear' ? (route.kind === 'city' ? 0.0022 : 0.0016) : 1.6 / world.visibility_m;
  scene.fog = new THREE.FogExp2(color, density);
  const night = world.weather === 'night_rain';
  hemi.intensity = {clear: 1.0, monsoon: 0.55, haze: 0.7, night_rain: 0.12}[world.weather];
  sun.intensity = {clear: 2.4, monsoon: 0.5, haze: 0.9, night_rain: 0.05}[world.weather];
  sun.color.set(world.weather === 'haze' ? 0xffc27a : 0xfff4e0);
  headlight.intensity = night ? 400 : (world.weather === 'monsoon' ? 60 : 0);
  if (rain) { scene.remove(rain); rain.geometry.dispose(); rain = null; }
  if (world.grip < 0.6) {
    const n = 7000, pos = new Float32Array(n * 6);
    for (let i = 0; i < n; i++) {
      const x = (Math.random() - 0.5) * 140, y = Math.random() * 45, z = (Math.random() - 0.5) * 140;
      pos.set([x, y, z, x + 0.15, y - 1.1, z], i * 6);
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    rain = new THREE.LineSegments(geom, new THREE.LineBasicMaterial({color: night ? 0x8899aa : 0xc8d2dc, transparent: true, opacity: 0.45}));
    rain.frustumCulled = false;
    scene.add(rain);
  }
  $('condition').textContent = `${world.scene_title} · ${world.weather_title}` +
    (world.weather === 'clear' ? '' : ` · grip ${world.grip} · sight ${world.visibility_m} m`) + (world.guard ? ' · safety guard on' : '');
}

function updateRain(dt, center) {
  if (!rain) return;
  rain.position.set(center.x, center.y - 5, center.z);
  const p = rain.geometry.attributes.position.array;
  for (let i = 0; i < p.length; i += 6) {
    p[i + 1] -= 32 * dt; p[i + 4] -= 32 * dt;
    if (p[i + 4] < 0) { p[i + 1] += 45; p[i + 4] += 45; }
  }
  rain.geometry.attributes.position.needsUpdate = true;
  if (state.world.weather === 'monsoon' || state.world.weather === 'night_rain') {
    if (flash <= 0 && Math.random() < dt / 9) flash = 0.25;
    if (flash > 0) { flash -= dt; hemi.intensity = flash > 0.1 ? 2.2 : (state.world.weather === 'monsoon' ? 0.55 : 0.12); }
  }
}

// ---------------------------------------------------------------- cars
// Each car is four meshes (paint, glass and tyres, head lamps, tail lamps): draw calls
// dominate the frame time on integrated GPUs. Body types share HighwayEnv's 5 m footprint.
const lamps = (x, y) => mergeGeometries([0.6, -0.6].map((z) => new THREE.BoxGeometry(0.08, 0.16, 0.42).translate(x, y, z)));
const wheelGeos = [[1.45, 0.86], [1.45, -0.86], [-1.45, 0.86], [-1.45, -0.86]].map(([x, z]) =>
  new THREE.CylinderGeometry(0.34, 0.34, 0.26, 14).rotateX(Math.PI / 2).translate(x, 0.34, z));
const bodyType = (body, glass, lampY = 0.75) => ({body, dark: mergeGeometries([...glass, ...wheelGeos]),
  head: lamps(2.31, lampY), tail: lamps(-2.31, lampY + 0.03)});
const carTypes = [
  bodyType(new THREE.BoxGeometry(4.6, 0.8, 1.85).translate(0, 0.62, 0), [new THREE.BoxGeometry(2.5, 0.62, 1.6).translate(-0.25, 1.3, 0)]),  // Sedan.
  bodyType(new THREE.BoxGeometry(4.7, 0.95, 1.9).translate(0, 0.7, 0), [new THREE.BoxGeometry(3.3, 0.72, 1.72).translate(-0.3, 1.53, 0)], 0.8),  // MPV / SUV.
  bodyType(new THREE.BoxGeometry(4.9, 0.85, 1.9).translate(0, 0.68, 0), [new THREE.BoxGeometry(1.8, 0.72, 1.75).translate(0.5, 1.45, 0)], 0.8),  // Pick-up.
  bodyType(new THREE.BoxGeometry(4.8, 1.75, 1.95).translate(0, 1.15, 0), [new THREE.BoxGeometry(0.12, 0.75, 1.75).translate(2.37, 1.55, 0)], 0.8),  // Van.
];
const TYPE_MIX = [0, 0, 1, 0, 2, 1, 3, 0, 0, 1];
const dark = mat(0x161c24, {roughness: 0.3, metalness: 0.5});
const palette = [0x2f6fd6, 0xf1f1f1, 0x9ea6ae, 0x1f2937, 0xb91c1c, 0x0f766e, 0x6d28d9, 0xd4b483, 0x334155, 0x60a5fa];

function labelSprite(text) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = 'rgba(10,20,30,.8)';
  g.beginPath(); g.roundRect(4, 8, 248, 48, 12); g.fill();
  g.fillStyle = '#4ade80'; g.font = 'bold 30px Segoe UI, Arial'; g.textAlign = 'center';
  g.fillText(text, 128, 44);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map: new THREE.CanvasTexture(c), depthTest: false}));
  sprite.scale.set(4.4, 1.1, 1);
  sprite.position.set(0, 3.1, 0);
  sprite.renderOrder = 10;
  return sprite;
}

function makeCar(id, role) {
  const color = role === 0 ? 0x22c55e : role === 2 ? 0xf97316 : role === 3 ? 0x9ca3af : palette[id % palette.length];
  const g = new THREE.Group();
  const paint = mat(color, {roughness: 0.35, metalness: 0.35});
  const geo = carTypes[role === 0 ? 0 : TYPE_MIX[id % TYPE_MIX.length]];
  const body = new THREE.Mesh(geo.body, paint);
  const cabin = new THREE.Mesh(geo.dark, dark);
  body.castShadow = cabin.castShadow = true;
  const head = new THREE.MeshStandardMaterial({color: 0xffffff, emissive: 0xfff2c8, emissiveIntensity: 0.4});
  const tail = new THREE.MeshStandardMaterial({color: 0x550000, emissive: 0xff1a1a, emissiveIntensity: 0.3});
  g.add(body, cabin, new THREE.Mesh(geo.head, head), new THREE.Mesh(geo.tail, tail));
  g.userData = {paint, head, tail, role, baseColor: new THREE.Color(color)};
  if (role === 0) g.add(labelSprite('AI · V21'));
  scene.add(g);
  return g;
}

function carFor(id, role) {
  let car = cars.get(id);
  if (!car || car.userData.role !== role) {
    if (car) scene.remove(car);
    car = makeCar(id, role);
    cars.set(id, car);
  }
  return car;
}

function placeCar(car, x, y, z, yaw, pitch, braking, crashed, night, roll = 0) {
  car.position.set(x, z, -y);
  car.rotation.set(-roll, yaw, pitch, 'YZX');
  car.visible = true;
  const u = car.userData;
  u.tail.emissiveIntensity = braking ? 3.0 : (night ? 1.0 : 0.3);
  u.head.emissiveIntensity = night ? 2.5 : 0.4;
  u.paint.color.copy(crashed ? new THREE.Color(0xdc2626) : u.baseColor);
}

// Scenery traffic: drawn only, not part of the simulation.
function buildScenery(world) {
  const cfg = W[route.kind];
  if (!cfg.oppositeLanes) return;
  const speed = route.kind === 'city' ? 11 : 26;
  for (let i = 0; i < 28; i++) {
    scenery.push({id: 100000 + i, d: cfg.oppositeLanes[i % 4], s: rand() * 900 - 200, v: speed * (0.85 + rand() * 0.3), kind: 'opposite'});
  }
  if (route.kind !== 'city') return;
  // Junction traffic on paths that never share lanes with the simulated cars: at a turn,
  // straight on from the far side of the avenue, and left turns from the cross street.
  const same = (p, q) => Math.abs(p.x - q.x) < 1e-3 && Math.abs(p.y - q.y) < 1e-3;
  cityBoxes.forEach((box, index) => {
    const flows = [];
    if (box.B) {
      const straight = box.arms.find((a) => a.name === 'straight'), far = box.arms.find((a) => a.name === 'far');
      flows.push(flowPath(box, straight, box.arms[0], 0, AVENUE.lane));
      const leftOfTravel = P2.left({x: -far.a.x, y: -far.a.y});
      flows.push(flowPath(box, far, box.arms.find((a) => same(a.a, leftOfTravel)), 1, AVENUE.turnLane));
    } else {
      flows.push(flowPath(box, box.arms[2], box.arms[3], 1, SIDE_ROAD.lane), flowPath(box, box.arms[3], box.arms[2], 1, SIDE_ROAD.lane));
    }
    flows.forEach((flow, k) => {
      for (let c = 0; c < 3; c++) scenery.push({id: 200000 + index * 20 + k * 5 + c, kind: 'flow', flow, index, dist: c * 30, v: 9 + rand() * 2});
    });
  });
}

// Polyline from 125 m out on one arm, through the box, to 100 m out on another (keeping left).
function flowPath(box, from, to, phase, lane) {
  const P = box.P, e1 = P2.at(P, from.a, from.start, -lane), e2 = P2.at(P, to.a, to.start, lane);
  const pts = [P2.at(P, from.a, from.start + 125, -lane), P2.at(P, from.a, from.start + 9, -lane), e1];
  const m = {x: -from.a.x, y: -from.a.y}, a2 = to.a;
  const det = m.x * a2.y - m.y * a2.x;
  if (Math.abs(det) > 1e-6) {  // Turning: quadratic curve with its corner where the two lanes meet.
    const t = ((e2.x - e1.x) * a2.y - (e2.y - e1.y) * a2.x) / det, C = P2.add(e1, m, t);
    for (let i = 1; i < 12; i++) {
      const u = i / 12, w0 = (1 - u) ** 2, w1 = 2 * (1 - u) * u, w2 = u * u;
      pts.push({x: w0 * e1.x + w1 * C.x + w2 * e2.x, y: w0 * e1.y + w1 * C.y + w2 * e2.y});
    }
  }
  pts.push(e2, P2.at(P, to.a, to.start + 100, lane));
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y));
  return {pts, cum, length: cum[cum.length - 1], stop: cum[1], phase};
}

function alongFlow(flow, dist) {
  let i = 1;
  while (i < flow.cum.length - 1 && flow.cum[i] < dist) i++;
  const a = flow.pts[i - 1], b = flow.pts[i], u = (dist - flow.cum[i - 1]) / Math.max(flow.cum[i] - flow.cum[i - 1], 1e-6);
  return {x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u, yaw: Math.atan2(b.y - a.y, b.x - a.x)};
}

function updateScenery(dt, egoS, frame, night) {
  for (const c of scenery) {
    const car = carFor(c.id, 3);
    if (c.kind === 'opposite') {
      let v = c.v;
      if (route.kind === 'city') {
        // Oncoming traffic waits at the stop line where it enters a junction box.
        const k = cityBoxes.findIndex((b) => c.s > b.sOut + 6 && c.s < b.sOut + 14);
        if (k >= 0 && frame.lights[k][route.junctions[k].turn ? 1 : 0] !== 'G') v = 0;
      }
      c.s -= v * dt;
      if (c.s < egoS - 260) c.s = egoS + 500 + rand() * 300;
      if (c.s > egoS + 900) c.s = egoS - 200;
      const p = route.point(c.s, c.d);
      placeCar(car, p.x, -p.z, p.y, yawAt(c.s) + Math.PI, 0, v === 0, false, night, -Math.atan(route.at(c.s).b));
    } else {
      if (Math.abs(route.junctions[c.index].s - egoS) > 350) { car.visible = false; continue; }
      const flow = c.flow, green = frame.lights[c.index][flow.phase] === 'G';
      let limit = Infinity;
      for (const o of scenery) if (o.flow === flow && o !== c && o.dist > c.dist) limit = Math.min(limit, o.dist - 8);
      if (!green && c.dist <= flow.stop) limit = Math.min(limit, flow.stop);
      const next = Math.max(c.dist, Math.min(c.dist + c.v * dt, limit));
      const moving = next > c.dist + 1e-4 || dt === 0;
      c.dist = next >= flow.length ? 0 : next;
      const p = alongFlow(flow, c.dist);
      placeCar(car, p.x, p.y, 0, p.yaw, 0, !moving, false, night);
    }
  }
}

// ---------------------------------------------------------------- playback
function frameAt(t) {
  const f = state.frames;
  if (!f.length) return null;
  const pos = Math.min(t / state.world.frame_dt, f.length - 1);
  const i = Math.floor(pos);
  return {a: f[i], b: f[Math.min(i + 1, f.length - 1)], u: pos - i};
}

const lerpAngle = (a, b, u) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * u;
const camState = {pos: new THREE.Vector3(), look: new THREE.Vector3(), init: false};

// Mouse look-around. Drag slides the view along the road (it follows the bends and keeps
// moving with the AI car); right-drag or Shift-drag rotates; the wheel zooms; double-click
// returns to the car. The range matches the traffic the server sends (200 m behind, 480 ahead).
const view = {ahead: 0, side: 0, turn: 0, tilt: 0, zoom: 1, drag: null};
const clamp = THREE.MathUtils.clamp;
const freeView = () => view.ahead !== 0 || view.side !== 0 || view.turn !== 0 || view.tilt !== 0 || view.zoom !== 1;

function updateViewUi() {
  const follow = $('follow');
  follow.classList.toggle('hidden', !freeView());
  const where = Math.abs(view.ahead) < 1 ? '' : view.ahead > 0 ? ` · ${Math.round(view.ahead)} m ahead` : ` · ${Math.round(-view.ahead)} m behind`;
  follow.textContent = `Back to AI car${where}`;
}

function resetView() {
  Object.assign(view, {ahead: 0, side: 0, turn: 0, tilt: 0, zoom: 1});
  updateViewUi();
}

canvas.addEventListener('pointerdown', (e) => {
  view.drag = {x: e.clientX, y: e.clientY, rotate: e.button === 2 || e.shiftKey};
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add('dragging');
});
canvas.addEventListener('pointermove', (e) => {
  if (!view.drag) return;
  const dx = e.clientX - view.drag.x, dy = e.clientY - view.drag.y;
  view.drag.x = e.clientX;
  view.drag.y = e.clientY;
  if (view.drag.rotate) {
    view.turn -= dx * 0.005;
    view.tilt = clamp(view.tilt + dy * 0.004, -0.35, 1.2);
  } else {
    // Like dragging a map: pull the road towards you to see further ahead.
    const metresPerPixel = 0.35 * view.zoom * (state.camera === 'Top' ? 2.5 : 1);
    view.ahead = clamp(view.ahead + dy * metresPerPixel, -200, 450);
    view.side = clamp(view.side + dx * metresPerPixel * 0.3, -60, 60);
  }
  updateViewUi();
});
const endDrag = () => { view.drag = null; canvas.classList.remove('dragging'); };
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('dblclick', resetView);
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  view.zoom = clamp(view.zoom * Math.exp(e.deltaY * 0.001), 0.35, 3);
  updateViewUi();
}, {passive: false});

// Accident case: cones and a warning triangle behind the wrecks (display only).
let incidentGroup = null;
function buildIncident(wrecks) {
  incidentGroup = new THREE.Group();
  const s0 = Math.min(...wrecks.map((w) => w[0])), ds = wrecks.map((w) => w[1]);
  const lo = Math.min(...ds) - 2.2, hi = Math.max(...ds) + 2.2;
  const cone = new THREE.ConeGeometry(0.22, 0.75, 10).translate(0, 0.375, 0);
  const orange = new THREE.MeshStandardMaterial({color: 0xff6a00, emissive: 0x401000});
  for (let i = 0; i <= 8; i++) {  // Taper from the open lane edge across the blocked lanes.
    const s = s0 - 45 + i * 4.5, d = hi + (lo - hi) * (1 - i / 8);
    const p = route.point(s, d, 0.02);
    const m = new THREE.Mesh(cone, orange);
    m.position.copy(p);
    incidentGroup.add(m);
  }
  const triangle = new THREE.Mesh(new THREE.ConeGeometry(0.5, 0.05, 3).rotateX(Math.PI / 2),
    new THREE.MeshStandardMaterial({color: 0xff2020, emissive: 0x500000}));
  triangle.position.copy(route.point(s0 - 70, (lo + hi) / 2, 0.5));
  triangle.rotation.y = yawAt(s0 - 70) - Math.PI / 2;
  incidentGroup.add(triangle);
  worldGroup.add(incidentGroup);
}

function drawFrame(dt) {
  const fr = frameAt(state.t);
  if (!fr) return;
  const {a, b, u} = fr;
  const night = state.world.weather === 'night_rain';
  const next = new Map(b.vehicles.map((v) => [v[0], v]));
  const seen = new Set();
  let ego = null;
  for (const va of a.vehicles) {
    const vb = next.get(va[0]) || va;
    const [id, x0, y0, z0, yaw0, p0, , brake, role, crashed] = va;
    const x = x0 + (vb[1] - x0) * u, y = y0 + (vb[2] - y0) * u, z = z0 + (vb[3] - z0) * u;
    const yaw = lerpAngle(yaw0, vb[4], u), pitch = p0 + (vb[5] - p0) * u;
    const roll = (va[10] ?? 0) + ((vb[10] ?? 0) - (va[10] ?? 0)) * u;
    const car = carFor(id, role);
    placeCar(car, x, y, z, yaw, pitch, brake, crashed, night, roll);
    seen.add(id);
    if (role === 0) ego = {x, y, z, yaw, pitch};
  }
  for (const [id, car] of cars) if (!seen.has(id) && id < 100000) car.visible = false;
  if (a.incident && a.incident.length) {
    if (!incidentGroup) buildIncident(a.incident);
    const blink = Math.floor(performance.now() / 380) % 2 === 0;  // Hazard lights on the wrecks.
    for (const v of a.vehicles) {
      if (v[8] !== 2) continue;
      const u = cars.get(v[0]).userData;
      u.tail.emissiveIntensity = blink ? 4 : 0.1;
      u.head.emissiveIntensity = blink ? 3 : 0.1;
    }
  }
  for (const head of lightHeads) {
    const states = a.lights[head.index];
    if (!states) continue;
    const st = head.cross ? states[1] : states[0];
    for (const k of ['R', 'A', 'G']) head.lamps[k].emissiveIntensity = st === k ? 4 : 0.05;
  }
  updateScenery(state.playing ? dt * state.speed : 0, a.ego.s, a, night);
  if (ego) moveCamera(ego, a.ego.s + (b.ego.s - a.ego.s) * u, (a.ego.d ?? 0) + ((b.ego.d ?? 0) - (a.ego.d ?? 0)) * u, dt);
  updateHud(a);
}

function moveCamera(ego, egoS, egoD, dt) {
  const car = new THREE.Vector3(ego.x, ego.z, -ego.y);
  // The view centres on the car, or on the road point the user dragged to.
  const shifted = view.ahead !== 0 || view.side !== 0;
  const target = shifted ? route.point(egoS + view.ahead, egoD + view.side) : car;
  const yaw = (shifted ? yawAt(egoS + view.ahead) : ego.yaw) + view.turn;
  const fwd = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
  const side = new THREE.Vector3(fwd.z, 0, -fwd.x);
  const z = view.zoom, up = (h) => new THREE.Vector3(0, h, 0);
  const mode = state.camera === 'Hood' && freeView() ? 'Chase' : state.camera;
  let pos, look;
  switch (mode) {
    case 'Drone': pos = target.clone().addScaledVector(fwd, -38 * z).add(up((26 + view.tilt * 25) * z)).addScaledVector(side, 10 * z);
      look = target.clone().addScaledVector(fwd, 30); break;
    case 'Top': pos = target.clone().add(up(95 * z)).addScaledVector(fwd, 25 * z * (1 - view.tilt));
      look = target.clone().addScaledVector(fwd, 26); break;
    case 'Hood': pos = target.clone().addScaledVector(fwd, 0.6).add(up(1.55));
      look = target.clone().addScaledVector(fwd, 40).add(up(1.3)); break;
    default: pos = target.clone().addScaledVector(fwd, -13 * z).add(up((5.2 + view.tilt * 12) * z));
      look = target.clone().addScaledVector(fwd, 16).add(up(1.4));
  }
  const k = camState.init && mode !== 'Hood' ? 1 - Math.exp(-dt * (view.drag ? 12 : 5)) : 1;
  camState.pos.lerp(pos, k);
  camState.look.lerp(look, k);
  camState.init = true;
  camera.position.copy(camState.pos);
  camera.lookAt(camState.look);
  sun.position.copy(target).add(new THREE.Vector3(60, 120, 40));  // Shadows where the user looks.
  sun.target.position.copy(target);
  const carFwd = new THREE.Vector3(Math.cos(ego.yaw), 0, -Math.sin(ego.yaw));
  headlight.position.copy(car).addScaledVector(carFwd, 2).add(new THREE.Vector3(0, 1, 0));
  headlight.target.position.copy(car).addScaledVector(carFwd, 40);
  updateRain(dt, camState.pos);
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

// HUD only. Thresholds match the risk config: near miss TTC 3 s, safe headway 1.5 s.
const RISK = {ttc: {danger: 3, caution: 5, full: 10}, thw: {danger: 1, caution: 1.5, full: 3}};
const GAUGE_KMH = 140;
const ICON = (d) => `<svg viewBox="0 0 24 24">${d}</svg>`;
const DECISIONS = {
  'Slower': ['brake', ICON('<path d="M12 5v14M6 13l6 6 6-6"/>')],
  'Faster': ['speed', ICON('<path d="M12 19V5M6 11l6-6 6 6"/>')],
  'Keep lane': ['keep', ICON('<path d="M5 12h14"/>')],
  'Change lane left': ['lane', ICON('<path d="M19 12H5M11 6l-6 6 6 6"/>')],
  'Change lane right': ['lane', ICON('<path d="M5 12h14M13 6l6 6-6 6"/>')],
};

function riskMetric(name, value) {
  const r = RISK[name], known = value != null && value < 99;
  $(name).textContent = known ? `${value.toFixed(1)} s` : '—';
  $(`${name}-cell`).dataset.level = !known ? 'clear' : value < r.danger ? 'danger' : value < r.caution ? 'caution' : 'safe';
  $(`${name}-bar`).style.width = `${known ? Math.min(100, 100 * value / r.full) : 0}%`;
}

function updateHud(f) {
  const e = f.ego;
  $('hud').classList.remove('hidden');
  const kmh = Math.round(e.speed * 3.6);
  $('kmh').textContent = kmh;
  $('speed-arc').style.strokeDasharray = `${75 * Math.min(1, kmh / GAUGE_KMH)} 100`;
  $('time').textContent = `${clock(f.t)} / ${clock(state.world.duration_s)}`;
  riskMetric('ttc', e.ttc);
  riskMetric('thw', e.thw);
  $('lane').textContent = `${e.lane} of 4`;
  $('grade').textContent = `${e.grade > 0 ? '+' : ''}${e.grade}%`;
  $('seen').textContent = e.visible;
  $('near').textContent = f.near_misses;
  $('changes').textContent = f.lane_changes;
  $('decision').textContent = e.model_action;
  const [kind, icon] = DECISIONS[e.model_action] || ['keep', ''];
  const box = $('decision-box');
  if (box.dataset.action !== e.model_action) {
    box.dataset.action = e.model_action;
    box.dataset.kind = kind;
    $('decision-icon').innerHTML = icon;
  }
  const rule = $('rule');
  rule.classList.toggle('hidden', !e.rule);
  if (e.rule) rule.textContent = `Rule: ${e.rule} → ${e.action}`;
  const sig = $('signal');
  sig.classList.toggle('hidden', !e.signal);
  if (e.signal) {
    sig.querySelector('.lamps').className = `lamps ${e.signal.state}`;
    $('signal-dist').textContent = `${Math.max(0, Math.round(e.signal.distance))} m`;
    $('signal-turn').textContent = e.signal.turn > 0 ? 'turn left' : e.signal.turn < 0 ? 'turn right' : 'straight';
  }
  let text = '', cls = '';
  const last = state.frames[state.frames.length - 1];
  const atEnd = state.done && f === last;
  if (state.error) { text = `Simulation error: ${state.error}`; cls = 'bad'; }
  else if (atEnd && last.status === 'collision') { text = `${last.reason} at ${clock(last.t)}`; cls = 'bad'; }
  else if (atEnd) { text = `Completed ${clock(last.t)} without a collision`; cls = 'ok'; }
  else if (e.event_active) { text = 'Scripted event in progress'; cls = 'warn'; }
  else if (!state.done && bufferAhead() < 1 && state.playing) { text = 'Simulating ahead…'; }
  banner(text, cls);
}

function banner(text, cls = '') {
  const b = $('banner');
  b.textContent = text;
  b.className = text ? cls : 'hidden';
}

async function poll(session) {
  // One loop per run; a loop for an older run simply stops.
  while (session === state.session && !state.done) {
    try {
      const data = await api.frames(session, state.frames.length);
      if (session !== state.session) break;
      state.frames.push(...data.frames);
      state.done = data.done;
      state.error = data.error;
      if (data.error) break;
    } catch (err) {
      state.error = String(err);
      break;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
}

// ---------------------------------------------------------------- controls
function segmented(el, items, current, onPick) {
  el.innerHTML = '';
  for (const [key, label] of items) {
    const b = document.createElement('button');
    b.textContent = label;
    b.dataset.key = key;
    b.classList.toggle('on', String(key) === String(current));
    b.onclick = () => { [...el.children].forEach((c) => c.classList.toggle('on', c === b)); onPick(key); };
    el.appendChild(b);
  }
}

function syncChoice() {
  const c = state.choice;
  $('event-group').classList.toggle('hidden', c.scene !== 'highway');
  const guard = $('guard');
  guard.disabled = c.scene === 'city';
  guard.checked = c.scene === 'city' ? true : c.guard;
  $('guard-hint').textContent = c.scene === 'city'
    ? 'Always on in the city: the rule layer handles signals, queues and turns.'
    : 'Brakes when time-to-collision with a visible car ahead is under 3 s.';
  $('scene-seed').value = c.scene === 'highway' ? state.options.event_scene_seeds[c.event] : state.options.scene_seeds[c.scene];
}

let runRequest = 0;
async function run() {
  const c = state.choice;
  const request = ++runRequest;
  $('run').disabled = true;
  $('hud').classList.add('hidden');
  banner('Loading the V21 model and building the world…');
  try {
    const body = {...c, guard: c.scene === 'city' || c.guard, scene_seed: Number($('scene-seed').value)};
    const data = await api.start(body);
    if (request !== runRequest) return;  // A newer run was requested meanwhile.
    Object.assign(state, {session: data.session, world: data.world, frames: [], done: false, error: null, t: 0, playing: true});
    camState.init = false;
    incidentGroup = null;
    resetView();
    buildWorld(data.world);
    perf.frames = 0; perf.since = performance.now();  // World building is not rendering time.
    $('play').disabled = $('restart').disabled = false;
    $('play').textContent = 'Pause';
    banner('');
    poll(data.session);
  } catch (err) {
    if (request === runRequest) banner(String(err.message || err), 'bad');
  } finally {
    if (request === runRequest) $('run').disabled = false;
  }
}

async function init() {
  state.options = await api.options();
  const o = state.options;
  segmented($('scene'), [['highway', 'Highway'], ['city', 'City']], 'highway', (k) => { state.choice.scene = k; syncChoice(); });
  segmented($('weather'), Object.entries(o.weather), 'clear', (k) => { state.choice.weather = k; });
  $('event').innerHTML = Object.entries(o.events).map(([k, v]) => `<option value="${k}">${k === 'normal' ? 'None' : v}</option>`).join('');
  $('event').onchange = (e) => { state.choice.event = e.target.value; syncChoice(); };
  $('seed').innerHTML = o.seeds.map((s) => `<option value="${s}">${s}</option>`).join('');
  $('seed').onchange = (e) => { state.choice.seed = Number(e.target.value); };
  $('guard').onchange = (e) => { state.choice.guard = e.target.checked; };
  segmented($('speed'), [[1, '1×'], [2, '2×'], [4, '4×']], 1, (k) => { state.speed = Number(k); });
  segmented($('camera'), [['Chase', 'Chase'], ['Drone', 'Drone'], ['Top', 'Top'], ['Hood', 'Hood']], 'Chase', (k) => { state.camera = k; });
  $('run').onclick = run;
  $('collapse').onclick = () => {
    const collapsed = $('panel').classList.toggle('collapsed');
    $('collapse').textContent = collapsed ? '+' : '–';
  };
  $('follow').onclick = resetView;
  $('play').onclick = () => { state.playing = !state.playing; $('play').textContent = state.playing ? 'Pause' : 'Play'; };
  $('restart').onclick = () => { state.t = 0; state.playing = true; camState.init = false; $('play').textContent = 'Pause'; };
  syncChoice();
  run();
}

const bufferAhead = () => (state.frames.length - 1) * state.world.frame_dt - state.t;

// Frame rate check: on a slow GPU drop shadows and render at 75% resolution.
const perf = {frames: 0, since: performance.now(), low: false};
function measure(now) {
  perf.frames++;
  if (now - perf.since < 2000) return;
  const fps = perf.frames * 1000 / (now - perf.since);
  if (fps < 30 && !perf.low && state.world && document.visibilityState === 'visible') {
    perf.low = true;
    sun.castShadow = false;
    renderer.setPixelRatio(0.75);
    resize();
  }
  $('fps').textContent = `${Math.round(fps)} fps${perf.low ? ' · reduced quality' : ''}`;
  perf.frames = 0;
  perf.since = now;
}

let last = performance.now();
function loop(now) {
  const dt = Math.min((now - last) / 1000, 0.5);
  last = now;
  if (state.world) {
    const end = (state.frames.length - 1) * state.world.frame_dt;
    // While the simulation is ahead play at full speed; as the buffer runs low, slow down
    // smoothly to the simulation's own pace instead of stopping and jumping.
    const rate = state.done ? 1 : THREE.MathUtils.clamp((bufferAhead() - 0.3) / 1.2, 0, 1);
    if (state.playing) state.t = Math.min(state.t + dt * state.speed * rate, Math.max(end, 0));
    if (state.done && state.t >= end && state.playing) { state.playing = false; $('play').textContent = 'Play'; }
    drawFrame(dt);
  }
  sky.position.copy(camera.position);
  renderer.render(scene, camera);
  measure(now);
  requestAnimationFrame(loop);
}

window.safedrive = {renderer, scene, camera, state, sun, get route() { return route; }, get terrain() { return terrain; }};  // For debugging in the browser console.
init().catch((err) => banner(String(err), 'bad'));
requestAnimationFrame(loop);
