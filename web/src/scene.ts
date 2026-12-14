import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { MipBloomPass } from "./bloom";
import { getTopicColor } from "./palette";
import {
  BG_STAR_FRAGMENT_SHADER,
  BG_STAR_VERTEX_SHADER,
  NEBULA_FRAGMENT_SHADER,
  NEBULA_VERTEX_SHADER,
  ORIGIN_FRAGMENT_SHADER,
  ORIGIN_VERTEX_SHADER,
  SKY_FRAGMENT_SHADER,
  SKY_VERTEX_SHADER,
  STAR_FRAGMENT_SHADER,
  STAR_VERTEX_SHADER,
} from "./shaders";
import {
  DEFAULT_VISUAL_SETTINGS,
  type Cluster,
  type GalaxyData,
  type PickResult,
  type VisualSettings,
} from "./types";

export const OVERVIEW_POS = new THREE.Vector3(0, 62, 168);
export const OVERVIEW_TARGET = new THREE.Vector3(0, 0, 0);
export const INTRO_START_POS = new THREE.Vector3(0, 80, 240);

interface CameraFlight {
  startPos: THREE.Vector3;
  endPos: THREE.Vector3;
  startTarget: THREE.Vector3;
  endTarget: THREE.Vector3;
  startTime: number;
  durationMs: number;
}

export interface GalaxyScene {
  renderer: THREE.WebGLRenderer;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  update(elapsedSec: number, nowMs: number): void;
  render(): void;
  resize(): void;
  flyTo(targetPos: THREE.Vector3, lookAt: THREE.Vector3, durationMs?: number): void;
  flyToStar(index: number): void;
  flyToCluster(cluster: Cluster): void;
  flyToOrigin(): void;
  resetCamera(): void;
  cancelFlight(): void;
  pick(ndcX: number, ndcY: number): PickResult;
  setHovered(result: PickResult): void;
  setSelectedIndex(index: number): void;
  setAutoRotateLocked(locked: boolean): void;
  applyFilter(matchMask: Uint8Array | null, activeTopicId: number | null): void;
  setConstellationsVisible(visible: boolean): void;
  setVisualSettings(settings: VisualSettings): void;
  findNearestInConstellation(starId: number, visited: Set<number>): number;
}

function hash01(n: number): number {
  let x = (n + 1) * 2654435761;
  x = ((x >>> 16) ^ x) * 0x45d9f3b;
  x = ((x >>> 16) ^ x) >>> 0;
  return x / 4294967295;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildCosmicSky(): {
  mesh: THREE.Mesh;
  uniforms: { uSkyBrightness: { value: number } };
} {
  const uniforms = {
    uSkyBrightness: { value: DEFAULT_VISUAL_SETTINGS.skyBrightness },
  };
  const mesh = new THREE.Mesh(
    new THREE.SphereGeometry(1, 36, 24),
    new THREE.ShaderMaterial({
      vertexShader: SKY_VERTEX_SHADER,
      fragmentShader: SKY_FRAGMENT_SHADER,
      uniforms,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false,
    }),
  );
  mesh.frustumCulled = false;
  mesh.renderOrder = -10;
  return { mesh, uniforms };
}

function buildBackgroundStars(pixelRatio: number): {
  points: THREE.Points;
  uniforms: {
    uTime: { value: number };
    uPixelRatio: { value: number };
    uBgOpacity: { value: number };
  };
} {
  const rand = mulberry32(133742);
  const farCount = 3000;
  const moteCount = 550;
  const total = farCount + moteCount;

  const pos = new Float32Array(total * 3);
  const col = new Float32Array(total * 3);
  const size = new Float32Array(total);
  const alpha = new Float32Array(total);
  const seed = new Float32Array(total);
  const drift = new Float32Array(total);

  const starTints = [
    new THREE.Color("#b6ceff"),
    new THREE.Color("#e8eefc"),
    new THREE.Color("#fff1dc"),
    new THREE.Color("#ffd7ae"),
    new THREE.Color("#c8bff0"),
  ];

  // Tilt matches the Milky Way band in SKY_FRAGMENT_SHADER (~32 deg)
  const ct = 0.848;
  const st = 0.53;

  for (let i = 0; i < farCount; i++) {
    const inBand = i < farCount * 0.48;
    const lon = rand() * Math.PI * 2;
    let lat: number;
    if (inBand) {
      // Approximate Gaussian latitude concentrated along the galactic band
      const g = (rand() + rand() + rand() - 1.5) * 0.36;
      lat = Math.max(-Math.PI * 0.49, Math.min(Math.PI * 0.49, g));
    } else {
      lat = Math.asin(rand() * 2 - 1);
    }

    const r = 300 + rand() * 260;
    const cosLat = Math.cos(lat);
    const gx = Math.cos(lon) * cosLat;
    const gy = Math.sin(lat);
    const gz = Math.sin(lon) * cosLat;

    // Inverse-tilt into world space so band stars align with the skybox Milky Way
    pos[i * 3] = gx * r;
    pos[i * 3 + 1] = (gy * ct + gz * st) * r;
    pos[i * 3 + 2] = (-gy * st + gz * ct) * r;

    const tint = starTints[Math.floor(rand() * starTints.length)];
    col[i * 3] = tint.r;
    col[i * 3 + 1] = tint.g;
    col[i * 3 + 2] = tint.b;

    const bright = Math.pow(rand(), 3.2);
    size[i] = 1.0 + bright * 1.9;
    alpha[i] = 0.08 + bright * 0.32;
    seed[i] = rand();
    drift[i] = 0;
  }

  // Subtle slow-drifting dust motes inside the galactic disc volume
  for (let j = 0; j < moteCount; j++) {
    const i = farCount + j;
    const angle = rand() * Math.PI * 2;
    const rad = 14 + Math.sqrt(rand()) * 112;
    const y = (rand() + rand() - 1.0) * 44;

    pos[i * 3] = Math.cos(angle) * rad;
    pos[i * 3 + 1] = y;
    pos[i * 3 + 2] = Math.sin(angle) * rad;

    const tint = starTints[Math.floor(rand() * starTints.length)];
    col[i * 3] = tint.r;
    col[i * 3 + 1] = tint.g;
    col[i * 3 + 2] = tint.b;

    size[i] = 1.1 + rand() * 1.1;
    alpha[i] = 0.08 + rand() * 0.14;
    seed[i] = rand();
    drift[i] = 1;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
  geom.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
  geom.setAttribute("aAlpha", new THREE.BufferAttribute(alpha, 1));
  geom.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));
  geom.setAttribute("aDrift", new THREE.BufferAttribute(drift, 1));

  const uniforms = {
    uTime: { value: 0 },
    uPixelRatio: { value: pixelRatio },
    uBgOpacity: { value: DEFAULT_VISUAL_SETTINGS.bgStarsOpacity },
  };

  const mat = new THREE.ShaderMaterial({
    vertexShader: BG_STAR_VERTEX_SHADER,
    fragmentShader: BG_STAR_FRAGMENT_SHADER,
    uniforms,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
  });

  const points = new THREE.Points(geom, mat);
  points.frustumCulled = false;
  points.renderOrder = -5;
  return { points, uniforms };
}

function buildNebulaClouds(data: GalaxyData): {
  mesh: THREE.Mesh;
  alphaAttr: THREE.InstancedBufferAttribute;
  baseAlphas: Float32Array;
  cloudTopics: Int32Array;
  uniforms: {
    uTime: { value: number };
    uNebulaOpacity: { value: number };
    uNebulaScale: { value: number };
  };
} {
  const rand = mulberry32(90210);
  const { positions, stars, clusters } = data;

  const cloudPos: number[] = [];
  const cloudCol: number[] = [];
  const cloudAcc: number[] = [];
  const cloudSize: number[] = [];
  const cloudAlpha: number[] = [];
  const cloudSeed: number[] = [];
  const cloudTopics: number[] = [];

  const primary = new THREE.Color();
  const accent = new THREE.Color();
  const hsl = { h: 0, s: 0, l: 0 };

  const pushPuff = (
    x: number,
    y: number,
    z: number,
    baseHex: string,
    sz: number,
    al: number,
    topicId: number,
    hueShift: number,
  ) => {
    primary.set(baseHex);
    primary.getHSL(hsl);
    // Rich astrophotography saturation at restrained luminance so clouds don't wash out stars
    primary.setHSL(hsl.h, Math.min(1, hsl.s * 1.28 + 0.08), hsl.l * 0.62);
    accent.setHSL((hsl.h + hueShift + 1) % 1, Math.min(1, hsl.s * 1.35 + 0.12), hsl.l * 0.42);

    cloudPos.push(x, y, z);
    cloudCol.push(primary.r, primary.g, primary.b);
    cloudAcc.push(accent.r, accent.g, accent.b);
    cloudSize.push(sz);
    cloudAlpha.push(al);
    cloudSeed.push(rand());
    cloudTopics.push(topicId);
  };

  for (const cluster of clusters) {
    if (cluster.topic_id < 0) continue;
    const hex = getTopicColor(cluster.topic_id);
    const hueShift = cluster.topic_id % 2 === 0 ? 0.075 : -0.075;

    const members: { idx: number; dist: number; score: number }[] = [];
    for (let i = 0; i < stars.length; i++) {
      if (stars[i].topic_id !== cluster.topic_id) continue;
      const dx = positions[i * 3] - cluster.x;
      const dy = positions[i * 3 + 1] - cluster.y;
      const dz = positions[i * 3 + 2] - cluster.z;
      members.push({ idx: i, dist: Math.hypot(dx, dy, dz), score: stars[i].topic_score });
    }
    if (members.length === 0) continue;

    members.sort((a, b) => a.dist - b.dist);
    const medianR = members[Math.floor(members.length / 2)].dist;
    const coreMembers = members.filter((m) => m.dist <= Math.max(medianR * 1.55, 8));
    const spread = THREE.MathUtils.clamp(medianR, 7, 24);

    // 2 soft atmospheric heart clouds around the constellation centroid
    for (let c = 0; c < 2; c++) {
      pushPuff(
        cluster.x + (rand() - 0.5) * spread * 0.5,
        cluster.y + (rand() - 0.5) * spread * 0.3,
        cluster.z + (rand() - 0.5) * spread * 0.5,
        hex,
        spread * (1.75 + rand() * 0.65),
        0.044 + rand() * 0.016,
        cluster.topic_id,
        hueShift,
      );
    }

    // Sub-cluster filament clouds distributed across member stars via farthest-point picks
    const subCount = THREE.MathUtils.clamp(Math.round(Math.sqrt(cluster.count) * 0.45), 4, 11);
    const anchors: number[] = [];
    const pool = coreMembers.length > 0 ? coreMembers : members;
    if (pool.length > 0) {
      anchors.push(pool[0].idx);
      while (anchors.length < subCount && anchors.length < pool.length) {
        let bestIdx = -1;
        let bestMinD2 = -1;
        // Sample up to 60 candidates per pick for fast, spread-out coverage
        const stride = Math.max(1, Math.floor(pool.length / 60));
        for (let p = 0; p < pool.length; p += stride) {
          const cand = pool[p].idx;
          const cx = positions[cand * 3];
          const cy = positions[cand * 3 + 1];
          const cz = positions[cand * 3 + 2];
          let minD2 = Infinity;
          for (const a of anchors) {
            const dx = cx - positions[a * 3];
            const dy = cy - positions[a * 3 + 1];
            const dz = cz - positions[a * 3 + 2];
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < minD2) minD2 = d2;
          }
          if (minD2 > bestMinD2) {
            bestMinD2 = minD2;
            bestIdx = cand;
          }
        }
        if (bestIdx === -1) break;
        anchors.push(bestIdx);
      }
    }

    for (const idx of anchors) {
      pushPuff(
        positions[idx * 3] + (rand() - 0.5) * 4.5,
        positions[idx * 3 + 1] + (rand() - 0.5) * 3.0,
        positions[idx * 3 + 2] + (rand() - 0.5) * 4.5,
        hex,
        15 + rand() * 19,
        0.032 + rand() * 0.022,
        cluster.topic_id,
        hueShift,
      );
    }
  }

  // Soft warm rose-gold & deep indigo gas wisps cradling the (0, 0, 0) galactic core
  const coreHexes = ["#d98fa8", "#c99b7d", "#6d74b8"];
  for (let i = 0; i < 10; i++) {
    const ang = (i / 10) * Math.PI * 2 + rand() * 0.4;
    const rad = 5 + rand() * 24;
    pushPuff(
      Math.cos(ang) * rad,
      (rand() - 0.5) * 10,
      Math.sin(ang) * rad,
      coreHexes[i % coreHexes.length],
      26 + rand() * 22,
      0.026 + rand() * 0.015,
      -1,
      0.06,
    );
  }

  const plane = new THREE.PlaneGeometry(1, 1);
  const geom = new THREE.InstancedBufferGeometry();
  geom.index = plane.index;
  geom.attributes.position = plane.attributes.position;
  geom.attributes.uv = plane.attributes.uv;
  geom.instanceCount = cloudTopics.length;

  const baseAlphas = new Float32Array(cloudAlpha);
  const alphaAttr = new THREE.InstancedBufferAttribute(new Float32Array(baseAlphas), 1);

  geom.setAttribute("aCloudPos", new THREE.InstancedBufferAttribute(new Float32Array(cloudPos), 3));
  geom.setAttribute("aCloudColor", new THREE.InstancedBufferAttribute(new Float32Array(cloudCol), 3));
  geom.setAttribute("aCloudAccent", new THREE.InstancedBufferAttribute(new Float32Array(cloudAcc), 3));
  geom.setAttribute("aCloudSize", new THREE.InstancedBufferAttribute(new Float32Array(cloudSize), 1));
  geom.setAttribute("aCloudAlpha", alphaAttr);
  geom.setAttribute("aCloudSeed", new THREE.InstancedBufferAttribute(new Float32Array(cloudSeed), 1));

  const uniforms = {
    uTime: { value: 0 },
    uNebulaOpacity: { value: DEFAULT_VISUAL_SETTINGS.nebulaOpacity },
    uNebulaScale: { value: DEFAULT_VISUAL_SETTINGS.nebulaScale },
  };

  const mat = new THREE.ShaderMaterial({
    vertexShader: NEBULA_VERTEX_SHADER,
    fragmentShader: NEBULA_FRAGMENT_SHADER,
    uniforms,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
  });

  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -2;

  return {
    mesh,
    alphaAttr,
    baseAlphas,
    cloudTopics: new Int32Array(cloudTopics),
    uniforms,
  };
}

function buildConstellationLines(data: GalaxyData): {
  lines: THREE.LineSegments;
  baseColors: Float32Array;
  vertexTopics: Int32Array;
} {
  const { positions, stars, clusters } = data;
  const linePos: number[] = [];
  const lineColors: number[] = [];
  const vertexTopics: number[] = [];
  const tmpColor = new THREE.Color();

  for (const cluster of clusters) {
    if (cluster.topic_id < 0) continue;

    const members: { idx: number; dist: number; score: number }[] = [];
    for (let i = 0; i < stars.length; i++) {
      if (stars[i].topic_id !== cluster.topic_id) continue;
      const dx = positions[i * 3] - cluster.x;
      const dy = positions[i * 3 + 1] - cluster.y;
      const dz = positions[i * 3 + 2] - cluster.z;
      members.push({ idx: i, dist: Math.hypot(dx, dy, dz), score: stars[i].topic_score });
    }
    if (members.length < 2) continue;

    const sortedDist = members.map((m) => m.dist).sort((a, b) => a - b);
    const medianR = sortedDist[Math.floor(sortedDist.length / 2)];
    const maxR = medianR > 0 ? medianR * 2 : Infinity;

    const pool = members
      .filter((m) => m.dist <= maxR)
      .sort((a, b) => b.score - a.score)
      .slice(0, 48)
      .map((m) => m.idx);

    if (pool.length < 2) continue;

    // Pick up to 7 well-spaced bright stars via farthest-point sampling so every
    // constellation draws readable star-chart lines instead of tiny overlapping knots
    const top: number[] = [pool[0]];
    while (top.length < 7 && top.length < pool.length) {
      let bestIdx = -1;
      let bestMinD2 = -1;
      for (const cand of pool) {
        if (top.includes(cand)) continue;
        const cx = positions[cand * 3];
        const cy = positions[cand * 3 + 1];
        const cz = positions[cand * 3 + 2];
        let minD2 = Infinity;
        for (const a of top) {
          const dx = cx - positions[a * 3];
          const dy = cy - positions[a * 3 + 1];
          const dz = cz - positions[a * 3 + 2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < minD2) minD2 = d2;
        }
        if (minD2 > bestMinD2) {
          bestMinD2 = minD2;
          bestIdx = cand;
        }
      }
      if (bestIdx === -1) break;
      top.push(bestIdx);
    }

    // Prim's MST over up to 7 anchor stars
    const n = top.length;
    const inTree = new Uint8Array(n);
    inTree[0] = 1;
    tmpColor.set(getTopicColor(cluster.topic_id));

    for (let step = 0; step < n - 1; step++) {
      let bestU = -1;
      let bestV = -1;
      let bestD2 = Infinity;

      for (let u = 0; u < n; u++) {
        if (!inTree[u]) continue;
        const au = top[u] * 3;
        for (let v = 0; v < n; v++) {
          if (inTree[v]) continue;
          const av = top[v] * 3;
          const dx = positions[au] - positions[av];
          const dy = positions[au + 1] - positions[av + 1];
          const dz = positions[au + 2] - positions[av + 2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestU = u;
            bestV = v;
          }
        }
      }

      if (bestU === -1 || bestV === -1) break;
      inTree[bestV] = 1;

      const iu = top[bestU] * 3;
      const iv = top[bestV] * 3;
      linePos.push(
        positions[iu],
        positions[iu + 1],
        positions[iu + 2],
        positions[iv],
        positions[iv + 1],
        positions[iv + 2],
      );
      lineColors.push(tmpColor.r, tmpColor.g, tmpColor.b, tmpColor.r, tmpColor.g, tmpColor.b);
      vertexTopics.push(cluster.topic_id, cluster.topic_id);
    }
  }

  const baseColors = new Float32Array(lineColors);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(linePos), 3));
  geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(baseColors), 3));

  const mat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: DEFAULT_VISUAL_SETTINGS.lineOpacity,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const lines = new THREE.LineSegments(geom, mat);
  lines.renderOrder = 0;

  return {
    lines,
    baseColors,
    vertexTopics: new Int32Array(vertexTopics),
  };
}

export function createGalaxyScene(container: HTMLElement, data: GalaxyData): GalaxyScene {
  const width = container.clientWidth || window.innerWidth;
  const height = container.clientHeight || window.innerHeight;
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);

  const renderer = new THREE.WebGLRenderer({
    antialias: false,
    alpha: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(width, height);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = DEFAULT_VISUAL_SETTINGS.exposure;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();

  const camera = new THREE.PerspectiveCamera(48, width / height, 0.5, 1200);
  camera.position.copy(INTRO_START_POS);

  const composerTarget = new THREE.WebGLRenderTarget(
    Math.floor(width * pixelRatio),
    Math.floor(height * pixelRatio),
    { type: THREE.HalfFloatType },
  );
  const composer = new EffectComposer(renderer, composerTarget);
  composer.setPixelRatio(pixelRatio);
  composer.setSize(width, height);
  composer.addPass(new RenderPass(scene, camera));
  const bloomPass = new MipBloomPass(
    Math.floor(width * pixelRatio),
    Math.floor(height * pixelRatio),
    {
      strength: DEFAULT_VISUAL_SETTINGS.bloomStrength,
      radius: DEFAULT_VISUAL_SETTINGS.bloomRadius,
      threshold: DEFAULT_VISUAL_SETTINGS.bloomThreshold,
      knee: DEFAULT_VISUAL_SETTINGS.bloomKnee,
      cap: DEFAULT_VISUAL_SETTINGS.bloomCap,
    },
  );
  composer.addPass(bloomPass);
  composer.addPass(new OutputPass());

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.055;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.14;
  controls.minDistance = 8;
  controls.maxDistance = 280;
  controls.target.copy(OVERVIEW_TARGET);

  // Layer 1: Infinite 3D procedural cosmic skybox (Milky Way + dark dust lanes)
  const cosmicSky = buildCosmicSky();
  scene.add(cosmicSky.mesh);

  // Layer 2: Distant deep-field background stars + gentle mid-disc dust motes
  const bgStars = buildBackgroundStars(pixelRatio);
  scene.add(bgStars.points);

  // Layer 3: Data-driven domain-warped volumetric constellation gas clouds
  const nebula = buildNebulaClouds(data);
  scene.add(nebula.mesh);

  // Layer 4: Constellation MST lines
  const { lines: constellationLines, baseColors: lineBaseColors, vertexTopics } =
    buildConstellationLines(data);
  scene.add(constellationLines);

  // Layer 5: Single-draw-call Noa starfield
  const count = data.stars.length;
  const colors = new Float32Array(count * 3);
  const sizes = new Float32Array(count);
  const baseAlphas = new Float32Array(count);
  const alphas = new Float32Array(count);
  const seeds = new Float32Array(count);
  const indices = new Float32Array(count);
  const tmpColor = new THREE.Color();

  for (let i = 0; i < count; i++) {
    const star = data.stars[i];
    const seed = hash01(star.id);
    seeds[i] = seed;
    indices[i] = i;

    tmpColor.set(getTopicColor(star.topic_id));
    colors[i * 3] = tmpColor.r;
    colors[i * 3 + 1] = tmpColor.g;
    colors[i * 3 + 2] = tmpColor.b;

    if (star.topic_id === -1) {
      sizes[i] = 2.2 + seed * 1.3;
      baseAlphas[i] = 0.32;
    } else {
      const score = Math.min(1, Math.max(0, star.topic_score));
      sizes[i] = 3.5 + score * 5.5;
      baseAlphas[i] = 0.7 + score * 0.3;
    }
    alphas[i] = baseAlphas[i];
  }

  const starGeom = new THREE.BufferGeometry();
  starGeom.setAttribute("position", new THREE.BufferAttribute(data.positions, 3));
  starGeom.setAttribute("aColor", new THREE.BufferAttribute(colors, 3));
  starGeom.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
  const alphaAttr = new THREE.BufferAttribute(alphas, 1);
  starGeom.setAttribute("aAlpha", alphaAttr);
  starGeom.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
  starGeom.setAttribute("aIndex", new THREE.BufferAttribute(indices, 1));

  const starUniforms = {
    uTime: { value: 0 },
    uPixelRatio: { value: pixelRatio },
    uHoveredIndex: { value: -1 },
    uSelectedIndex: { value: -1 },
    uSizeScale: { value: DEFAULT_VISUAL_SETTINGS.sizeScale },
    uMaxPointSize: { value: DEFAULT_VISUAL_SETTINGS.maxPointSize },
    uCoreSharpness: { value: DEFAULT_VISUAL_SETTINGS.coreSharpness },
    uCoreBrightness: { value: DEFAULT_VISUAL_SETTINGS.coreBrightness },
    uHaloStrength: { value: DEFAULT_VISUAL_SETTINGS.haloStrength },
    uHaloFalloff: { value: DEFAULT_VISUAL_SETTINGS.haloFalloff },
    uCoreWhite: { value: DEFAULT_VISUAL_SETTINGS.coreWhite },
    uSpikeStrength: { value: DEFAULT_VISUAL_SETTINGS.spikeStrength },
  };

  const starMat = new THREE.ShaderMaterial({
    vertexShader: STAR_VERTEX_SHADER,
    fragmentShader: STAR_FRAGMENT_SHADER,
    uniforms: starUniforms,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
  });

  const starPoints = new THREE.Points(starGeom, starMat);
  starPoints.renderOrder = 2;
  scene.add(starPoints);

  // Layer 6: Origin (0, 0, 0) Easter-egg star
  const originUniforms = {
    uTime: { value: 0 },
    uScale: { value: 7.5 },
    uHovered: { value: 0 },
  };
  const originMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    new THREE.ShaderMaterial({
      vertexShader: ORIGIN_VERTEX_SHADER,
      fragmentShader: ORIGIN_FRAGMENT_SHADER,
      uniforms: originUniforms,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      transparent: true,
    }),
  );
  originMesh.frustumCulled = false;
  originMesh.renderOrder = 3;
  scene.add(originMesh);

  const originHitSphere = new THREE.Mesh(
    new THREE.SphereGeometry(2.6, 12, 12),
    new THREE.MeshBasicMaterial({ visible: false }),
  );
  scene.add(originHitSphere);

  // Camera flight & auto-rotate pause logic
  let flight: CameraFlight | null = null;
  let autoRotateLocked = false;
  let resumeTimer: number | null = null;
  let originHoveredTarget = 0;
  let currentMatchMask: Uint8Array | null = null;

  const pauseAutoRotateTemporarily = () => {
    controls.autoRotate = false;
    if (resumeTimer !== null) window.clearTimeout(resumeTimer);
    resumeTimer = window.setTimeout(() => {
      resumeTimer = null;
      if (!autoRotateLocked) controls.autoRotate = true;
    }, 5500);
  };

  const cancelFlight = () => {
    flight = null;
  };

  controls.addEventListener("start", () => {
    cancelFlight();
    pauseAutoRotateTemporarily();
  });

  renderer.domElement.addEventListener("pointerdown", cancelFlight, { passive: true });
  renderer.domElement.addEventListener("wheel", cancelFlight, { passive: true });

  const flyTo = (targetPos: THREE.Vector3, lookAt: THREE.Vector3, durationMs = 1400) => {
    flight = {
      startPos: camera.position.clone(),
      endPos: targetPos.clone(),
      startTarget: controls.target.clone(),
      endTarget: lookAt.clone(),
      startTime: performance.now(),
      durationMs,
    };
  };

  const flyToStar = (index: number) => {
    const p = new THREE.Vector3(
      data.positions[index * 3],
      data.positions[index * 3 + 1],
      data.positions[index * 3 + 2],
    );
    const dir = camera.position.clone().sub(p);
    if (dir.lengthSq() < 0.01) dir.set(0, 0.35, 1);
    dir.normalize();
    const targetPos = p.clone().addScaledVector(dir, 16).add(new THREE.Vector3(0, 1.8, 0));
    flyTo(targetPos, p, 1300);
  };

  const flyToCluster = (cluster: Cluster) => {
    const center = new THREE.Vector3(cluster.x, cluster.y, cluster.z);
    const outward =
      center.lengthSq() > 1 ? center.clone().normalize() : new THREE.Vector3(0, 0.3, 1);
    const targetPos = center
      .clone()
      .addScaledVector(outward, 52)
      .add(new THREE.Vector3(0, 18, 0));
    flyTo(targetPos, center, 1400);
  };

  const flyToOrigin = () => {
    const dir = camera.position.clone();
    if (dir.lengthSq() < 0.01) dir.set(0, 0.35, 1);
    dir.normalize();
    const targetPos = dir.multiplyScalar(15).add(new THREE.Vector3(0, 1.5, 0));
    flyTo(targetPos, new THREE.Vector3(0, 0, 0), 1500);
  };

  const resetCamera = () => {
    flyTo(OVERVIEW_POS, OVERVIEW_TARGET, 1400);
  };

  // Picking (only Origin Star + Noa stars — background stars & nebula clouds are ignored)
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  const pick = (ndcX: number, ndcY: number): PickResult => {
    pointer.set(ndcX, ndcY);
    raycaster.setFromCamera(pointer, camera);

    const originHits = raycaster.intersectObject(originHitSphere, false);
    if (originHits.length > 0) return { kind: "origin" };

    const camDist = camera.position.distanceTo(controls.target);
    raycaster.params.Points.threshold = THREE.MathUtils.clamp(camDist * 0.014, 1.0, 2.5);

    const hits = raycaster.intersectObject(starPoints, false);
    if (hits.length === 0) return null;

    let bestIdx = -1;
    let bestScore = Infinity;
    for (const hit of hits) {
      if (hit.index === undefined) continue;
      const dimmed = currentMatchMask !== null && currentMatchMask[hit.index] === 0;
      const penalty = dimmed ? 100 : 0;
      const score = penalty + (hit.distanceToRay ?? 0) * 10 + hit.distance * 0.01;
      if (score < bestScore) {
        bestScore = score;
        bestIdx = hit.index;
      }
    }
    return bestIdx >= 0 ? { kind: "star", index: bestIdx } : null;
  };

  const setHovered = (result: PickResult) => {
    if (result?.kind === "origin") {
      starUniforms.uHoveredIndex.value = -1;
      originHoveredTarget = 1;
    } else if (result?.kind === "star") {
      starUniforms.uHoveredIndex.value = result.index;
      originHoveredTarget = 0;
    } else {
      starUniforms.uHoveredIndex.value = -1;
      originHoveredTarget = 0;
    }
  };

  const setSelectedIndex = (index: number) => {
    starUniforms.uSelectedIndex.value = index;
  };

  const setAutoRotateLocked = (locked: boolean) => {
    autoRotateLocked = locked;
    if (locked) {
      controls.autoRotate = false;
      if (resumeTimer !== null) {
        window.clearTimeout(resumeTimer);
        resumeTimer = null;
      }
    } else {
      controls.autoRotate = true;
    }
  };

  const applyFilter = (matchMask: Uint8Array | null, activeTopicId: number | null) => {
    currentMatchMask = matchMask;
    const arr = alphaAttr.array as Float32Array;
    if (!matchMask) {
      arr.set(baseAlphas);
    } else {
      for (let i = 0; i < count; i++) {
        arr[i] = matchMask[i] ? Math.min(1.0, baseAlphas[i] * 1.25) : 0.08;
      }
    }
    alphaAttr.needsUpdate = true;

    // Emphasize active constellation lines and gently dim others
    const lineColorAttr = constellationLines.geometry.getAttribute("color") as THREE.BufferAttribute;
    const lc = lineColorAttr.array as Float32Array;
    for (let i = 0; i < vertexTopics.length; i++) {
      const mult =
        activeTopicId === null ? 1.0 : vertexTopics[i] === activeTopicId ? 1.55 : 0.1;
      lc[i * 3] = lineBaseColors[i * 3] * mult;
      lc[i * 3 + 1] = lineBaseColors[i * 3 + 1] * mult;
      lc[i * 3 + 2] = lineBaseColors[i * 3 + 2] * mult;
    }
    lineColorAttr.needsUpdate = true;

    // Emphasize active constellation gas clouds and dim unrelated nebulae
    const na = nebula.alphaAttr.array as Float32Array;
    for (let i = 0; i < nebula.cloudTopics.length; i++) {
      const mult =
        activeTopicId === null
          ? 1.0
          : nebula.cloudTopics[i] === activeTopicId
            ? 1.35
            : 0.16;
      na[i] = nebula.baseAlphas[i] * mult;
    }
    nebula.alphaAttr.needsUpdate = true;
  };

  const setConstellationsVisible = (visible: boolean) => {
    constellationLines.visible = visible;
  };

  const setVisualSettings = (s: VisualSettings) => {
    starUniforms.uSizeScale.value = s.sizeScale;
    starUniforms.uMaxPointSize.value = s.maxPointSize;
    starUniforms.uCoreSharpness.value = s.coreSharpness;
    starUniforms.uCoreBrightness.value = s.coreBrightness;
    starUniforms.uHaloStrength.value = s.haloStrength;
    starUniforms.uHaloFalloff.value = s.haloFalloff;
    starUniforms.uCoreWhite.value = s.coreWhite;
    starUniforms.uSpikeStrength.value = s.spikeStrength;

    bloomPass.strength = s.bloomStrength;
    bloomPass.radius = s.bloomRadius;
    bloomPass.threshold = s.bloomThreshold;
    bloomPass.knee = s.bloomKnee;
    bloomPass.cap = s.bloomCap;

    nebula.uniforms.uNebulaOpacity.value = s.nebulaOpacity;
    nebula.uniforms.uNebulaScale.value = s.nebulaScale;
    cosmicSky.uniforms.uSkyBrightness.value = s.skyBrightness;
    bgStars.uniforms.uBgOpacity.value = s.bgStarsOpacity;
    (constellationLines.material as THREE.LineBasicMaterial).opacity = s.lineOpacity;

    renderer.toneMappingExposure = s.exposure;
  };

  const findNearestInConstellation = (starId: number, visited: Set<number>): number => {
    const topicId = data.stars[starId].topic_id;
    const sx = data.positions[starId * 3];
    const sy = data.positions[starId * 3 + 1];
    const sz = data.positions[starId * 3 + 2];

    let bestIdx = -1;
    let bestD2 = Infinity;
    for (let i = 0; i < count; i++) {
      if (i === starId || visited.has(i)) continue;
      if (topicId >= 0 && data.stars[i].topic_id !== topicId) continue;
      const dx = data.positions[i * 3] - sx;
      const dy = data.positions[i * 3 + 1] - sy;
      const dz = data.positions[i * 3 + 2] - sz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    if (bestIdx !== -1) return bestIdx;

    for (let i = 0; i < count; i++) {
      if (i === starId) continue;
      if (topicId >= 0 && data.stars[i].topic_id !== topicId) continue;
      const dx = data.positions[i * 3] - sx;
      const dy = data.positions[i * 3 + 1] - sy;
      const dz = data.positions[i * 3 + 2] - sz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    return bestIdx === -1 ? (starId + 1) % count : bestIdx;
  };

  const update = (elapsedSec: number, nowMs: number) => {
    starUniforms.uTime.value = elapsedSec;
    originUniforms.uTime.value = elapsedSec;
    bgStars.uniforms.uTime.value = elapsedSec;
    nebula.uniforms.uTime.value = elapsedSec;
    originUniforms.uHovered.value += (originHoveredTarget - originUniforms.uHovered.value) * 0.14;

    const originDist = camera.position.length();
    originUniforms.uScale.value = THREE.MathUtils.clamp(originDist * 0.085, 4.2, 13.5);

    if (flight) {
      const t = Math.min(1, (nowMs - flight.startTime) / flight.durationMs);
      const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      camera.position.lerpVectors(flight.startPos, flight.endPos, ease);
      controls.target.lerpVectors(flight.startTarget, flight.endTarget, ease);
      if (t >= 1) flight = null;
    }

    controls.update();
  };

  const render = () => {
    composer.render();
  };

  const resize = () => {
    const w = container.clientWidth || window.innerWidth;
    const h = container.clientHeight || window.innerHeight;
    const pr = Math.min(window.devicePixelRatio || 1, 2);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(pr);
    renderer.setSize(w, h);
    composer.setPixelRatio(pr);
    composer.setSize(w, h);
    starUniforms.uPixelRatio.value = pr;
    bgStars.uniforms.uPixelRatio.value = pr;
  };

  return {
    renderer,
    camera,
    controls,
    update,
    render,
    resize,
    flyTo,
    flyToStar,
    flyToCluster,
    flyToOrigin,
    resetCamera,
    cancelFlight,
    pick,
    setHovered,
    setSelectedIndex,
    setAutoRotateLocked,
    applyFilter,
    setConstellationsVisible,
    setVisualSettings,
    findNearestInConstellation,
  };
}
