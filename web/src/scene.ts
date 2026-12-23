import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { MipBloomPass } from "./bloom";
import { getTopicColor } from "./palette";
import {
  ASTEROID_FRAGMENT_SHADER,
  ASTEROID_VERTEX_SHADER,
  BG_STAR_FRAGMENT_SHADER,
  BG_STAR_VERTEX_SHADER,
  BRIDGE_DUST_FRAGMENT_SHADER,
  BRIDGE_DUST_VERTEX_SHADER,
  BRIDGE_FRAGMENT_SHADER,
  BRIDGE_VERTEX_SHADER,
  CLOUD_ATLAS_BAKE_FRAGMENT_SHADER,
  CLOUD_ATLAS_VERTEX_SHADER,
  DARK_CLOUD_FRAGMENT_SHADER,
  DARK_CLOUD_VERTEX_SHADER,
  DENSE_CLOUD_FRAGMENT_SHADER,
  DENSE_CLOUD_VERTEX_SHADER,
  FILAMENT_FRAGMENT_SHADER,
  FILAMENT_VERTEX_SHADER,
  NEBULA_FRAGMENT_SHADER,
  NEBULA_VERTEX_SHADER,
  ORIGIN_FRAGMENT_SHADER,
  ORIGIN_VERTEX_SHADER,
  SKY_BAKE_FRAGMENT_SHADER,
  SKY_BAKE_VERTEX_SHADER,
  SKY_FRAGMENT_SHADER,
  SKY_VERTEX_SHADER,
  STAR_FRAGMENT_SHADER,
  STAR_VERTEX_SHADER,
} from "./shaders";
import { createSpatialIndex } from "./spatial";
import {
  DEFAULT_VISUAL_SETTINGS,
  type Cluster,
  type GalaxyData,
  type PickResult,
  type VisualSettings,
} from "./types";

export const OVERVIEW_POS = new THREE.Vector3(-17, 46, -42);
export const OVERVIEW_TARGET = new THREE.Vector3(0, 0, 0);
export const INTRO_START_POS = new THREE.Vector3(0, 80, 240);

export function getOverviewPos(aspect: number): THREE.Vector3 {
  const pull = aspect < 0.9 ? THREE.MathUtils.clamp(0.9 / Math.max(aspect, 0.42), 1, 1.55) : 1;
  return OVERVIEW_POS.clone().multiplyScalar(pull);
}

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
  setSelectedIndex(index: number, visited?: Set<number>): void;
  setAutoRotateLocked(locked: boolean): void;
  applyFilter(matchMask: Uint8Array | null, activeTopicId: number | null): void;
  setConstellationsVisible(visible: boolean): void;
  setVisualSettings(settings: VisualSettings): void;
  setVerticalViewOffset(offsetPx: number): void;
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

function bakeCloudAtlas(renderer: THREE.WebGLRenderer): THREE.Texture {
  const target = new THREE.WebGLRenderTarget(1024, 1024, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    wrapS: THREE.ClampToEdgeWrapping,
    wrapT: THREE.ClampToEdgeWrapping,
    generateMipmaps: false,
    depthBuffer: false,
    stencilBuffer: false,
  });

  const bakeScene = new THREE.Scene();
  const orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const geom = new THREE.PlaneGeometry(2, 2);
  const mat = new THREE.ShaderMaterial({
    vertexShader: CLOUD_ATLAS_VERTEX_SHADER,
    fragmentShader: CLOUD_ATLAS_BAKE_FRAGMENT_SHADER,
    depthTest: false,
    depthWrite: false,
    blending: THREE.NoBlending,
  });
  bakeScene.add(new THREE.Mesh(geom, mat));

  const prevTarget = renderer.getRenderTarget();
  renderer.setRenderTarget(target);
  renderer.render(bakeScene, orthoCam);
  renderer.setRenderTarget(prevTarget);

  geom.dispose();
  mat.dispose();
  return target.texture;
}

function buildCosmicSky(renderer: THREE.WebGLRenderer, cubeSize: number): {
  mesh: THREE.Mesh;
  uniforms: { uSkyMap: { value: THREE.CubeTexture }; uSkyBrightness: { value: number } };
} {
  const cubeTarget = new THREE.WebGLCubeRenderTarget(cubeSize, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    generateMipmaps: false,
    depthBuffer: false,
    stencilBuffer: false,
  });

  const bakeScene = new THREE.Scene();
  const bakeGeom = new THREE.BoxGeometry(5, 5, 5);
  const bakeMat = new THREE.ShaderMaterial({
    vertexShader: SKY_BAKE_VERTEX_SHADER,
    fragmentShader: SKY_BAKE_FRAGMENT_SHADER,
    side: THREE.BackSide,
    depthTest: false,
    depthWrite: false,
    blending: THREE.NoBlending,
  });
  bakeScene.add(new THREE.Mesh(bakeGeom, bakeMat));

  const cubeCam = new THREE.CubeCamera(0.5, 10, cubeTarget);
  cubeCam.update(renderer, bakeScene);
  bakeGeom.dispose();
  bakeMat.dispose();

  const uniforms = {
    uSkyMap: { value: cubeTarget.texture },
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

function buildNebulaClouds(
  data: GalaxyData,
  cloudAtlas: THREE.Texture,
): {
  mesh: THREE.Mesh;
  alphaAttr: THREE.InstancedBufferAttribute;
  baseAlphas: Float32Array;
  cloudTopics: Int32Array;
  uniforms: {
    uTime: { value: number };
    uCloudAtlas: { value: THREE.Texture };
    uNebulaOpacity: { value: number };
    uNebulaScale: { value: number };
  };
} {
  const rand = mulberry32(90210);
  const { count, positions, topicIds, topicScores, clusters } = data;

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
    for (let i = 0; i < count; i++) {
      if (topicIds[i] !== cluster.topic_id) continue;
      const dx = positions[i * 3] - cluster.x;
      const dy = positions[i * 3 + 1] - cluster.y;
      const dz = positions[i * 3 + 2] - cluster.z;
      members.push({ idx: i, dist: Math.hypot(dx, dy, dz), score: topicScores[i] });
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
    uCloudAtlas: { value: cloudAtlas },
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

interface BridgeArc {
  a: Cluster;
  b: Cluster;
  sim: number;
  weight: number;
  p0: THREE.Vector3;
  ctrl: THREE.Vector3;
  p1: THREE.Vector3;
  dist: number;
  colA: THREE.Color;
  colB: THREE.Color;
}

function evalBezier(arc: BridgeArc, t: number, out: THREE.Vector3): THREE.Vector3 {
  const u = 1 - t;
  return out.set(
    u * u * arc.p0.x + 2 * u * t * arc.ctrl.x + t * t * arc.p1.x,
    u * u * arc.p0.y + 2 * u * t * arc.ctrl.y + t * t * arc.p1.y,
    u * u * arc.p0.z + 2 * u * t * arc.ctrl.z + t * t * arc.p1.z,
  );
}

function computeBridgeArcs(data: GalaxyData): BridgeArc[] {
  const validClusters = data.clusters.filter((c) => c.topic_id >= 0);
  const byId = new Map<number, Cluster>(validClusters.map((c) => [c.topic_id, c]));

  const raw: { a: Cluster; b: Cluster; sim: number }[] = [];
  const seen = new Set<string>();
  for (const c of validClusters) {
    if (!c.links) continue;
    for (const link of c.links) {
      const other = byId.get(link.target);
      if (!other || other.topic_id === c.topic_id) continue;
      const key =
        c.topic_id < other.topic_id
          ? `${c.topic_id}:${other.topic_id}`
          : `${other.topic_id}:${c.topic_id}`;
      if (seen.has(key)) continue;
      seen.add(key);
      raw.push({ a: c, b: other, sim: link.similarity });
    }
  }

  // Graceful fallback for legacy snapshots without precomputed 1024-D links: 3D Prim's MST
  if (raw.length === 0 && validClusters.length >= 2) {
    const n = validClusters.length;
    const inTree = new Uint8Array(n);
    inTree[0] = 1;
    for (let step = 0; step < n - 1; step++) {
      let bestU = -1;
      let bestV = -1;
      let bestD2 = Infinity;
      for (let u = 0; u < n; u++) {
        if (!inTree[u]) continue;
        const ca = validClusters[u];
        for (let v = 0; v < n; v++) {
          if (inTree[v]) continue;
          const cb = validClusters[v];
          const d2 = (ca.x - cb.x) ** 2 + (ca.y - cb.y) ** 2 + (ca.z - cb.z) ** 2;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestU = u;
            bestV = v;
          }
        }
      }
      if (bestU === -1 || bestV === -1) break;
      inTree[bestV] = 1;
      raw.push({ a: validClusters[bestU], b: validClusters[bestV], sim: 0.32 });
    }
  }

  const mid = new THREE.Vector3();
  const lift = new THREE.Vector3();

  return raw.map(({ a, b, sim }) => {
    const p0 = new THREE.Vector3(a.x, a.y, a.z);
    const p1 = new THREE.Vector3(b.x, b.y, b.z);
    const dist = p0.distanceTo(p1);
    mid.addVectors(p0, p1).multiplyScalar(0.5);

    // Subtle outward + upward bow so cosmic bridges sweep organically through galactic space
    lift.copy(mid);
    if (lift.lengthSq() < 1) lift.set(0, 1, 0);
    lift.normalize();
    lift.y += 0.55;
    lift.normalize();
    const ctrl = mid.clone().addScaledVector(lift, THREE.MathUtils.clamp(dist * 0.11, 1.8, 12));

    const weight = THREE.MathUtils.clamp((sim - 0.12) / 0.44, 0, 1);
    return {
      a,
      b,
      sim,
      weight,
      p0,
      ctrl,
      p1,
      dist,
      colA: new THREE.Color(getTopicColor(a.topic_id)),
      colB: new THREE.Color(getTopicColor(b.topic_id)),
    };
  });
}

interface MacroBridgeLayer {
  lines: THREE.LineSegments;
  alphaAttr: THREE.BufferAttribute;
  baseAlphas: Float32Array;
  edgeTopicsA: Int32Array;
  edgeTopicsB: Int32Array;
  vertsPerEdge: number;
  uniforms: {
    uTime: { value: number };
    uOpacity: { value: number };
  };
}

function buildMacroBridges(arcs: BridgeArc[]): MacroBridgeLayer {
  const SEGMENTS = 24;
  const vertsPerEdge = SEGMENTS * 2;
  const totalVerts = arcs.length * vertsPerEdge;

  const pos = new Float32Array(totalVerts * 3);
  const col = new Float32Array(totalVerts * 3);
  const tArr = new Float32Array(totalVerts);
  const baseAlphas = new Float32Array(totalVerts);
  const alphas = new Float32Array(totalVerts);
  const edgeTopicsA = new Int32Array(arcs.length);
  const edgeTopicsB = new Int32Array(arcs.length);

  const curA = new THREE.Vector3();
  const curB = new THREE.Vector3();
  const colMix = new THREE.Color();

  let vIdx = 0;
  for (let e = 0; e < arcs.length; e++) {
    const arc = arcs[e];
    edgeTopicsA[e] = arc.a.topic_id;
    edgeTopicsB[e] = arc.b.topic_id;
    const edgeAlpha = 0.36 + arc.weight * 0.84;

    for (let s = 0; s < SEGMENTS; s++) {
      const t0 = s / SEGMENTS;
      const t1 = (s + 1) / SEGMENTS;
      evalBezier(arc, t0, curA);
      evalBezier(arc, t1, curB);

      pos[vIdx * 3] = curA.x;
      pos[vIdx * 3 + 1] = curA.y;
      pos[vIdx * 3 + 2] = curA.z;
      colMix.lerpColors(arc.colA, arc.colB, t0);
      col[vIdx * 3] = colMix.r;
      col[vIdx * 3 + 1] = colMix.g;
      col[vIdx * 3 + 2] = colMix.b;
      tArr[vIdx] = t0;
      baseAlphas[vIdx] = edgeAlpha;
      alphas[vIdx] = edgeAlpha;
      vIdx++;

      pos[vIdx * 3] = curB.x;
      pos[vIdx * 3 + 1] = curB.y;
      pos[vIdx * 3 + 2] = curB.z;
      colMix.lerpColors(arc.colA, arc.colB, t1);
      col[vIdx * 3] = colMix.r;
      col[vIdx * 3 + 1] = colMix.g;
      col[vIdx * 3 + 2] = colMix.b;
      tArr[vIdx] = t1;
      baseAlphas[vIdx] = edgeAlpha;
      alphas[vIdx] = edgeAlpha;
      vIdx++;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
  geom.setAttribute("aT", new THREE.BufferAttribute(tArr, 1));
  const alphaAttr = new THREE.BufferAttribute(alphas, 1);
  geom.setAttribute("aAlpha", alphaAttr);

  const uniforms = {
    uTime: { value: 0 },
    uOpacity: { value: DEFAULT_VISUAL_SETTINGS.lineOpacity },
  };

  const mat = new THREE.ShaderMaterial({
    vertexShader: BRIDGE_VERTEX_SHADER,
    fragmentShader: BRIDGE_FRAGMENT_SHADER,
    uniforms,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
  });

  const lines = new THREE.LineSegments(geom, mat);
  lines.frustumCulled = false;
  lines.renderOrder = 0;

  return {
    lines,
    alphaAttr,
    baseAlphas,
    edgeTopicsA,
    edgeTopicsB,
    vertsPerEdge,
    uniforms,
  };
}

// Ionized nebula gas rivers tracing the 26 curved 1024-D semantic bridges
function buildBridgeGasClouds(
  arcs: BridgeArc[],
  cloudAtlas: THREE.Texture,
): {
  mesh: THREE.Mesh;
  alphaAttr: THREE.InstancedBufferAttribute;
  baseAlphas: Float32Array;
  topicsA: Int32Array;
  topicsB: Int32Array;
  uniforms: {
    uTime: { value: number };
    uCloudAtlas: { value: THREE.Texture };
    uNebulaOpacity: { value: number };
    uNebulaScale: { value: number };
  };
} {
  const rand = mulberry32(42424);
  const cloudPos: number[] = [];
  const cloudCol: number[] = [];
  const cloudAcc: number[] = [];
  const cloudSize: number[] = [];
  const cloudAlpha: number[] = [];
  const cloudSeed: number[] = [];
  const topicsA: number[] = [];
  const topicsB: number[] = [];

  const pt = new THREE.Vector3();
  const primary = new THREE.Color();
  const accent = new THREE.Color();
  const hsl = { h: 0, s: 0, l: 0 };

  for (const arc of arcs) {
    // Stronger semantic bridges form richer, denser gas rivers; long outer bridges still stay visibly connected
    const puffs = THREE.MathUtils.clamp(Math.round(arc.dist / 5.2) + Math.round(arc.weight * 4), 6, 14);
    for (let i = 0; i < puffs; i++) {
      const baseT = 0.1 + ((i + 0.5) / puffs) * 0.8;
      const t = THREE.MathUtils.clamp(baseT + (rand() - 0.5) * 0.04, 0.07, 0.93);
      evalBezier(arc, t, pt);

      const jitter = 1.4 + rand() * 2.4;
      const ang = rand() * Math.PI * 2;
      pt.x += Math.cos(ang) * jitter;
      pt.y += (rand() - 0.5) * jitter * 0.6;
      pt.z += Math.sin(ang) * jitter;

      primary.lerpColors(arc.colA, arc.colB, t);
      primary.getHSL(hsl);
      primary.setHSL(hsl.h, Math.min(1, hsl.s * 1.42 + 0.12), hsl.l * 0.52);

      accent.lerpColors(arc.colB, arc.colA, t);
      accent.getHSL(hsl);
      accent.setHSL(hsl.h, Math.min(1, hsl.s * 1.35 + 0.1), hsl.l * 0.34);

      const env = Math.sin(t * Math.PI);
      const sz = THREE.MathUtils.clamp(arc.dist * (0.24 + rand() * 0.15), 11, 27);
      const al = (0.026 + arc.weight * 0.042) * (0.68 + 0.32 * env);

      cloudPos.push(pt.x, pt.y, pt.z);
      cloudCol.push(primary.r, primary.g, primary.b);
      cloudAcc.push(accent.r, accent.g, accent.b);
      cloudSize.push(sz);
      cloudAlpha.push(al);
      cloudSeed.push(rand());
      topicsA.push(arc.a.topic_id);
      topicsB.push(arc.b.topic_id);
    }
  }

  const baseQuad = new THREE.PlaneGeometry(2, 2);
  const geom = new THREE.InstancedBufferGeometry();
  geom.index = baseQuad.index;
  geom.attributes.position = baseQuad.attributes.position;
  geom.attributes.uv = baseQuad.attributes.uv;
  geom.instanceCount = cloudSize.length;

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
    uCloudAtlas: { value: cloudAtlas },
    uNebulaOpacity: { value: DEFAULT_VISUAL_SETTINGS.bridgeClouds },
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
    topicsA: new Int32Array(topicsA),
    topicsB: new Int32Array(topicsB),
    uniforms,
  };
}

// Shimmering sub-bloom interstellar dust motes streaming slowly along each semantic bridge
function buildBridgeDust(
  arcs: BridgeArc[],
  pixelRatio: number,
): {
  points: THREE.Points;
  alphaAttr: THREE.BufferAttribute;
  baseAlphas: Float32Array;
  topicsA: Int32Array;
  topicsB: Int32Array;
  uniforms: {
    uTime: { value: number };
    uPixelRatio: { value: number };
    uDustOpacity: { value: number };
  };
} {
  const rand = mulberry32(7331);
  const counts = arcs.map((a) => 80 + Math.round(a.weight * 120));
  const total = counts.reduce((s, n) => s + n, 0);

  const dummyPos = new Float32Array(total * 3);
  const p0Arr = new Float32Array(total * 3);
  const ctrlArr = new Float32Array(total * 3);
  const p1Arr = new Float32Array(total * 3);
  const offArr = new Float32Array(total * 3);
  const colAArr = new Float32Array(total * 3);
  const colBArr = new Float32Array(total * 3);
  const tArr = new Float32Array(total);
  const speedArr = new Float32Array(total);
  const sizeArr = new Float32Array(total);
  const baseAlphas = new Float32Array(total);
  const alphas = new Float32Array(total);
  const topicsA = new Int32Array(total);
  const topicsB = new Int32Array(total);

  let idx = 0;
  for (let e = 0; e < arcs.length; e++) {
    const arc = arcs[e];
    const n = counts[e];
    const tubeR = THREE.MathUtils.clamp(arc.dist * 0.11, 2.2, 6.2);

    for (let i = 0; i < n; i++) {
      // Soft Gaussian-like radial spread around the curved bridge spine
      const r = (rand() + rand() - 1) * tubeR;
      const r2 = (rand() + rand() - 1) * tubeR;
      const ry = (rand() + rand() - 1) * tubeR * 0.55;

      p0Arr[idx * 3] = arc.p0.x;
      p0Arr[idx * 3 + 1] = arc.p0.y;
      p0Arr[idx * 3 + 2] = arc.p0.z;

      ctrlArr[idx * 3] = arc.ctrl.x;
      ctrlArr[idx * 3 + 1] = arc.ctrl.y;
      ctrlArr[idx * 3 + 2] = arc.ctrl.z;

      p1Arr[idx * 3] = arc.p1.x;
      p1Arr[idx * 3 + 1] = arc.p1.y;
      p1Arr[idx * 3 + 2] = arc.p1.z;

      offArr[idx * 3] = r;
      offArr[idx * 3 + 1] = ry;
      offArr[idx * 3 + 2] = r2;

      colAArr[idx * 3] = arc.colA.r;
      colAArr[idx * 3 + 1] = arc.colA.g;
      colAArr[idx * 3 + 2] = arc.colA.b;

      colBArr[idx * 3] = arc.colB.r;
      colBArr[idx * 3 + 1] = arc.colB.g;
      colBArr[idx * 3 + 2] = arc.colB.b;

      tArr[idx] = rand();
      const dir = rand() < 0.5 ? 1 : -1;
      speedArr[idx] = dir * (0.0025 + rand() * 0.0045);
      sizeArr[idx] = 0.85 + rand() * 0.95;

      const al = (0.12 + arc.weight * 0.18) * (0.55 + rand() * 0.45);
      baseAlphas[idx] = al;
      alphas[idx] = al;
      topicsA[idx] = arc.a.topic_id;
      topicsB[idx] = arc.b.topic_id;
      idx++;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(dummyPos, 3));
  geom.setAttribute("aP0", new THREE.BufferAttribute(p0Arr, 3));
  geom.setAttribute("aCtrl", new THREE.BufferAttribute(ctrlArr, 3));
  geom.setAttribute("aP1", new THREE.BufferAttribute(p1Arr, 3));
  geom.setAttribute("aOffset", new THREE.BufferAttribute(offArr, 3));
  geom.setAttribute("aColorA", new THREE.BufferAttribute(colAArr, 3));
  geom.setAttribute("aColorB", new THREE.BufferAttribute(colBArr, 3));
  geom.setAttribute("aT", new THREE.BufferAttribute(tArr, 1));
  geom.setAttribute("aSpeed", new THREE.BufferAttribute(speedArr, 1));
  geom.setAttribute("aSize", new THREE.BufferAttribute(sizeArr, 1));
  const alphaAttr = new THREE.BufferAttribute(alphas, 1);
  geom.setAttribute("aAlpha", alphaAttr);

  const uniforms = {
    uTime: { value: 0 },
    uPixelRatio: { value: pixelRatio },
    uDustOpacity: { value: DEFAULT_VISUAL_SETTINGS.bridgeDust },
  };

  const mat = new THREE.ShaderMaterial({
    vertexShader: BRIDGE_DUST_VERTEX_SHADER,
    fragmentShader: BRIDGE_DUST_FRAGMENT_SHADER,
    uniforms,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
  });

  const points = new THREE.Points(geom, mat);
  points.frustumCulled = false;
  points.renderOrder = -1;

  return { points, alphaAttr, baseAlphas, topicsA, topicsB, uniforms };
}

// Faceted rim-lit silicate asteroid shards tumbling along semantic bridges & sparse outer belt
function buildAsteroidBelt(arcs: BridgeArc[]): {
  mesh: THREE.Mesh;
  alphaAttr: THREE.InstancedBufferAttribute;
  baseAlphas: Float32Array;
  topicsA: Int32Array;
  topicsB: Int32Array;
  uniforms: {
    uTime: { value: number };
    uAsteroidOpacity: { value: number };
  };
} {
  const rand = mulberry32(6161);

  // Build one craggy multi-faceted silicate rock geometry (80 triangles, organic silhouette)
  const baseRock = new THREE.IcosahedronGeometry(1, 1);
  const posAttr = baseRock.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = posAttr.getZ(i);
    // Smooth two-octave directional perturbation so shared corners stay watertight
    const n1 = Math.sin(x * 3.1 + y * 2.7 - z * 2.3) * 0.22;
    const n2 = Math.cos(x * 6.7 - y * 5.3 + z * 6.1) * 0.12;
    const h = Math.sin(x * 12.9898 + y * 78.233 + z * 37.719) * 43758.5453;
    const micro = ((h - Math.floor(h)) - 0.5) * 0.14;
    const f = 0.82 + n1 + n2 + micro;
    posAttr.setXYZ(i, x * f, y * f, z * f);
  }
  const facetedRock = baseRock.toNonIndexed();
  facetedRock.computeVertexNormals();
  baseRock.dispose();

  const astPos: number[] = [];
  const astScale: number[] = [];
  const astRot: number[] = [];
  const astTint: number[] = [];
  const astAlpha: number[] = [];
  const topicsA: number[] = [];
  const topicsB: number[] = [];

  const pt = new THREE.Vector3();
  const tint = new THREE.Color();

  const pushRock = (
    x: number,
    y: number,
    z: number,
    rad: number,
    color: THREE.Color,
    alpha: number,
    tA: number,
    tB: number,
  ) => {
    astPos.push(x, y, z);
    // Elongated / irregular rocky shard proportions
    astScale.push(
      rad * (0.65 + rand() * 0.85),
      rad * (0.45 + rand() * 0.65),
      rad * (0.65 + rand() * 0.85),
    );
    const ax = rand() * 2 - 1;
    const ay = rand() * 2 - 1;
    const az = rand() * 2 - 1;
    astRot.push(ax, ay, az, rand());
    astTint.push(color.r, color.g, color.b);
    astAlpha.push(alpha);
    topicsA.push(tA);
    topicsB.push(tB);
  };

  // Debris streams drifting along the 26 curved semantic bridges (kept delicate in scale)
  for (const arc of arcs) {
    const nRocks = 8 + Math.round(arc.weight * 14);
    const spread = THREE.MathUtils.clamp(arc.dist * 0.15, 2.8, 7.8);
    for (let i = 0; i < nRocks; i++) {
      const t = 0.16 + rand() * 0.68;
      evalBezier(arc, t, pt);
      pt.x += (rand() + rand() - 1) * spread;
      pt.y += (rand() + rand() - 1) * spread * 0.55;
      pt.z += (rand() + rand() - 1) * spread;

      tint.lerpColors(arc.colA, arc.colB, t);
      const rad = 0.065 + Math.pow(rand(), 2.0) * 0.16;
      pushRock(pt.x, pt.y, pt.z, rad, tint, 0.72 + rand() * 0.25, arc.a.topic_id, arc.b.topic_id);
    }
  }

  // Sparse outer asteroid belt ringing the galactic rim for rich depth parallax
  const outerTint = new THREE.Color("#9ab0d4");
  for (let i = 0; i < 120; i++) {
    const ang = rand() * Math.PI * 2;
    const r = 84 + rand() * 54;
    const y = (rand() + rand() - 1) * 24;
    const rad = 0.09 + Math.pow(rand(), 1.8) * 0.2;
    pushRock(Math.cos(ang) * r, y, Math.sin(ang) * r, rad, outerTint, 0.62 + rand() * 0.28, -1, -1);
  }

  const geom = new THREE.InstancedBufferGeometry();
  geom.attributes.position = facetedRock.attributes.position;
  geom.attributes.normal = facetedRock.attributes.normal;
  geom.instanceCount = astAlpha.length;

  const baseAlphas = new Float32Array(astAlpha);
  const alphaAttr = new THREE.InstancedBufferAttribute(new Float32Array(baseAlphas), 1);

  geom.setAttribute("aAstPos", new THREE.InstancedBufferAttribute(new Float32Array(astPos), 3));
  geom.setAttribute("aAstScale", new THREE.InstancedBufferAttribute(new Float32Array(astScale), 3));
  geom.setAttribute("aAstRot", new THREE.InstancedBufferAttribute(new Float32Array(astRot), 4));
  geom.setAttribute("aAstTint", new THREE.InstancedBufferAttribute(new Float32Array(astTint), 3));
  geom.setAttribute("aAstAlpha", alphaAttr);

  const uniforms = {
    uTime: { value: 0 },
    uAsteroidOpacity: { value: DEFAULT_VISUAL_SETTINGS.asteroids },
  };

  const mat = new THREE.ShaderMaterial({
    vertexShader: ASTEROID_VERTEX_SHADER,
    fragmentShader: ASTEROID_FRAGMENT_SHADER,
    uniforms,
    blending: THREE.NormalBlending,
    depthTest: true,
    depthWrite: true,
    transparent: true,
  });

  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -1;

  return {
    mesh,
    alphaAttr,
    baseAlphas,
    topicsA: new Int32Array(topicsA),
    topicsB: new Int32Array(topicsB),
    uniforms,
  };
}

// Dark molecular absorption clouds (Horsehead / Coal Sack rifts carving contrast into glowing gas)
function buildDarkDustClouds(
  data: GalaxyData,
  arcs: BridgeArc[],
  cloudAtlas: THREE.Texture,
): {
  mesh: THREE.Mesh;
  uniforms: {
    uTime: { value: number };
    uCloudAtlas: { value: THREE.Texture };
    uDarkOpacity: { value: number };
    uNebulaScale: { value: number };
  };
} {
  const rand = mulberry32(31415);
  const cloudPos: number[] = [];
  const cloudRim: number[] = [];
  const cloudSize: number[] = [];
  const cloudAlpha: number[] = [];
  const cloudSeed: number[] = [];

  const pt = new THREE.Vector3();
  const rim = new THREE.Color();

  const pushDark = (x: number, y: number, z: number, sz: number, al: number, color: THREE.Color) => {
    cloudPos.push(x, y, z);
    cloudRim.push(color.r, color.g, color.b);
    cloudSize.push(sz);
    cloudAlpha.push(al);
    cloudSeed.push(rand());
  };

  // 1. Dark dust lanes weaving along the flanks of constellation nebulae for dramatic relief
  for (const c of data.clusters) {
    if (c.topic_id < 0) continue;
    rim.set(getTopicColor(c.topic_id));
    const count = 2;
    for (let i = 0; i < count; i++) {
      const ang = rand() * Math.PI * 2;
      const offset = 5.5 + rand() * 10.5;
      pushDark(
        c.x + Math.cos(ang) * offset,
        c.y + (rand() - 0.5) * 6.5,
        c.z + Math.sin(ang) * offset,
        11 + rand() * 11,
        0.48 + rand() * 0.22,
        rim,
      );
    }
  }

  // 2. Dark molecular filaments flanking the stronger semantic bridges
  for (const arc of arcs) {
    if (arc.weight < 0.22) continue;
    const count = arc.weight > 0.55 ? 2 : 1;
    for (let i = 0; i < count; i++) {
      const t = 0.25 + rand() * 0.5;
      evalBezier(arc, t, pt);
      const side = (rand() < 0.5 ? 1 : -1) * (4.5 + rand() * 5.5);
      const ang = rand() * Math.PI * 2;
      rim.lerpColors(arc.colA, arc.colB, t);
      pushDark(
        pt.x + Math.cos(ang) * side,
        pt.y + (rand() - 0.5) * 5.5,
        pt.z + Math.sin(ang) * side,
        12 + rand() * 12,
        0.52 + rand() * 0.2,
        rim,
      );
    }
  }

  // 3. Broad deep-space dark dust rifts drifting across the galactic mid-plane
  const neutralRim = new THREE.Color("#5a6c94");
  for (let i = 0; i < 24; i++) {
    const ang = rand() * Math.PI * 2;
    const r = 16 + Math.sqrt(rand()) * 78;
    const y = (rand() + rand() - 1) * 18;
    pushDark(
      Math.cos(ang) * r,
      y,
      Math.sin(ang) * r,
      18 + rand() * 18,
      0.42 + rand() * 0.22,
      neutralRim,
    );
  }

  const baseQuad = new THREE.PlaneGeometry(2, 2);
  const geom = new THREE.InstancedBufferGeometry();
  geom.index = baseQuad.index;
  geom.attributes.position = baseQuad.attributes.position;
  geom.attributes.uv = baseQuad.attributes.uv;
  geom.instanceCount = cloudSize.length;

  geom.setAttribute("aCloudPos", new THREE.InstancedBufferAttribute(new Float32Array(cloudPos), 3));
  geom.setAttribute("aCloudRim", new THREE.InstancedBufferAttribute(new Float32Array(cloudRim), 3));
  geom.setAttribute("aCloudSize", new THREE.InstancedBufferAttribute(new Float32Array(cloudSize), 1));
  geom.setAttribute("aCloudAlpha", new THREE.InstancedBufferAttribute(new Float32Array(cloudAlpha), 1));
  geom.setAttribute("aCloudSeed", new THREE.InstancedBufferAttribute(new Float32Array(cloudSeed), 1));

  const uniforms = {
    uTime: { value: 0 },
    uCloudAtlas: { value: cloudAtlas },
    uDarkOpacity: { value: DEFAULT_VISUAL_SETTINGS.darkClouds },
    uNebulaScale: { value: DEFAULT_VISUAL_SETTINGS.nebulaScale },
  };

  const mat = new THREE.ShaderMaterial({
    vertexShader: DARK_CLOUD_VERTEX_SHADER,
    fragmentShader: DARK_CLOUD_FRAGMENT_SHADER,
    uniforms,
    blending: THREE.NormalBlending,
    depthWrite: false,
    transparent: true,
  });

  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -1;

  return { mesh, uniforms };
}

const DENSE_CLOUD_SLOTS = 24;

interface DenseCloudLayer {
  mesh: THREE.Mesh;
  alphaAttr: THREE.InstancedBufferAttribute;
  baseAlphas: Float32Array;
  cloudTopics: Int32Array;
  occlusionRadii: Float32Array;
  starUniformsVec: THREE.Vector4[];
  uniforms: {
    uTime: { value: number };
    uCloudAtlas: { value: THREE.Texture };
    uDenseOpacity: { value: number };
    uNebulaScale: { value: number };
  };
  syncStarOcclusion(): void;
}

// Sculpted semi-opaque colored cosmic dust banks & Bok globules (Carina / Pillars style)
// Physically obstruct nebulae behind them and pair 1-to-1 with 3D star extinction & reddening
function buildDenseClouds(
  data: GalaxyData,
  arcs: BridgeArc[],
  cloudAtlas: THREE.Texture,
): DenseCloudLayer {
  const rand = mulberry32(80809);
  const cloudPos: number[] = [];
  const lightPos: number[] = [];
  const shadowCols: number[] = [];
  const litCols: number[] = [];
  const rimCols: number[] = [];
  const cloudSize: number[] = [];
  const cloudAlpha: number[] = [];
  const cloudSeed: number[] = [];
  const cloudTopics: number[] = [];

  const baseCol = new THREE.Color();
  const shadowCol = new THREE.Color();
  const litCol = new THREE.Color();
  const rimCol = new THREE.Color();
  const warmChampagne = new THREE.Color("#ffe3be");
  const hsl = { h: 0, s: 0, l: 0 };

  const pushDense = (
    x: number,
    y: number,
    z: number,
    lx: number,
    ly: number,
    lz: number,
    radius: number,
    alpha: number,
    hex: string,
    topicId: number,
    isBokGlobule: boolean,
  ) => {
    if (cloudSize.length >= DENSE_CLOUD_SLOTS) return;
    baseCol.set(hex);
    baseCol.getHSL(hsl);

    if (isBokGlobule) {
      // Ink-dark velvety absorption knot with faint moody outer dust scatter
      shadowCol.setHSL(hsl.h, Math.min(1, hsl.s * 0.85 + 0.05), 0.009);
      litCol.setHSL(hsl.h, Math.min(1, hsl.s * 1.0 + 0.05), 0.034);
      rimCol.setHSL((hsl.h + 0.02) % 1, Math.min(1, hsl.s * 1.05), 0.24).lerp(warmChampagne, 0.2);
    } else {
      // Deep velvety colored cosmic dust bank (Carina / JWST palette): moody & rich, never bright paint
      shadowCol.setHSL(hsl.h, Math.min(1, hsl.s * 1.18 + 0.06), 0.015);
      litCol.setHSL(hsl.h, Math.min(1, hsl.s * 1.15 + 0.06), 0.072);
      rimCol.setHSL((hsl.h + 0.03) % 1, Math.min(1, hsl.s * 1.08 + 0.05), 0.36).lerp(warmChampagne, 0.22);
    }

    cloudPos.push(x, y, z);
    lightPos.push(lx, ly, lz);
    shadowCols.push(shadowCol.r, shadowCol.g, shadowCol.b);
    litCols.push(litCol.r, litCol.g, litCol.b);
    rimCols.push(rimCol.r, rimCol.g, rimCol.b);
    cloudSize.push(radius);
    cloudAlpha.push(alpha);
    cloudSeed.push(rand());
    cloudTopics.push(topicId);
  };

  // 1. 16 constellation-colored sculpted dust banks hugging the flanks of the 12 richest constellations
  //    (top 4 get a 2-puff overlapping sculpted dust tendril; next 8 get 1 rich colored dust bank)
  const ranked = data.clusters
    .filter((c) => c.topic_id >= 0)
    .sort((a, b) => b.count - a.count);

  const originKeepoutSq = 13 * 13;
  const pickFlank = (c: Cluster, ang: number, dist: number, yJit: number): [number, number, number] => {
    let x = c.x + Math.cos(ang) * dist;
    let y = c.y + yJit;
    let z = c.z + Math.sin(ang) * dist;
    // Keep the immediate (0, 0, 0) Origin Star Easter egg unobstructed
    if (x * x + y * y + z * z < originKeepoutSq) {
      x = c.x - Math.cos(ang) * dist;
      z = c.z - Math.sin(ang) * dist;
    }
    return [x, y, z];
  };

  const bankClusters = ranked.slice(0, 12);
  for (let idx = 0; idx < bankClusters.length; idx++) {
    const c = bankClusters[idx];
    const hex = getTopicColor(c.topic_id);
    const puffs = idx < 4 ? 2 : 1;
    const baseAng = rand() * Math.PI * 2;

    for (let p = 0; p < puffs; p++) {
      const ang = baseAng + p * (0.48 + rand() * 0.28);
      const offset = 6.5 + rand() * 5.8 + p * 3.8;
      const [x, y, z] = pickFlank(c, ang, offset, (rand() - 0.5) * 5.5);
      // Light direction blends host constellation core + (0, 0, 0) Origin Star
      const lx = c.x * 0.7;
      const ly = c.y * 0.7;
      const lz = c.z * 0.7;
      const rad = (p === 0 ? 11.2 : 9.0) + rand() * 4.2;
      pushDense(x, y, z, lx, ly, lz, rad, 0.84 + rand() * 0.08, hex, c.topic_id, false);
    }
  }

  // 2. 5 darker Bok-globule knots carved along the flanks of the strongest semantic bridges
  const strongArcs = [...arcs].sort((a, b) => b.weight - a.weight);
  const pt = new THREE.Vector3();
  const mixCol = new THREE.Color();
  for (let i = 0; i < Math.min(5, strongArcs.length); i++) {
    const arc = strongArcs[i];
    const t = 0.32 + rand() * 0.36;
    evalBezier(arc, t, pt);
    const ang = rand() * Math.PI * 2;
    const off = 5.0 + rand() * 4.5;
    const x = pt.x + Math.cos(ang) * off;
    const y = pt.y + (rand() - 0.5) * 4.5;
    const z = pt.z + Math.sin(ang) * off;
    mixCol.lerpColors(arc.colA, arc.colB, t);
    pushDense(
      x,
      y,
      z,
      pt.x,
      pt.y,
      pt.z,
      8.5 + rand() * 4.2,
      0.92 + rand() * 0.04,
      `#${mixCol.getHexString()}`,
      arc.a.topic_id,
      true,
    );
  }

  // 3. 3 mid-foreground sculpted colored dust banks for rich 3D parallax occlusion while orbiting
  const parallaxPalettes = ["#7c4c76", "#3d7080", "#875349"];
  for (let i = 0; i < 3; i++) {
    const ang = (i / 3) * Math.PI * 2 + 0.55 + (rand() - 0.5) * 0.35;
    const r = 36 + rand() * 18;
    const y = (rand() - 0.5) * 14;
    pushDense(
      Math.cos(ang) * r,
      y,
      Math.sin(ang) * r,
      0,
      0,
      0,
      10.5 + rand() * 3.5,
      0.82 + rand() * 0.08,
      parallaxPalettes[i],
      -1,
      false,
    );
  }

  const baseQuad = new THREE.PlaneGeometry(2, 2);
  const geom = new THREE.InstancedBufferGeometry();
  geom.index = baseQuad.index;
  geom.attributes.position = baseQuad.attributes.position;
  geom.attributes.uv = baseQuad.attributes.uv;
  geom.instanceCount = cloudSize.length;

  const baseAlphas = new Float32Array(cloudAlpha);
  const alphaAttr = new THREE.InstancedBufferAttribute(new Float32Array(baseAlphas), 1);

  geom.setAttribute("aCloudPos", new THREE.InstancedBufferAttribute(new Float32Array(cloudPos), 3));
  geom.setAttribute("aLightPos", new THREE.InstancedBufferAttribute(new Float32Array(lightPos), 3));
  geom.setAttribute("aShadowCol", new THREE.InstancedBufferAttribute(new Float32Array(shadowCols), 3));
  geom.setAttribute("aLitCol", new THREE.InstancedBufferAttribute(new Float32Array(litCols), 3));
  geom.setAttribute("aRimCol", new THREE.InstancedBufferAttribute(new Float32Array(rimCols), 3));
  geom.setAttribute("aCloudSize", new THREE.InstancedBufferAttribute(new Float32Array(cloudSize), 1));
  geom.setAttribute("aCloudAlpha", alphaAttr);
  geom.setAttribute("aCloudSeed", new THREE.InstancedBufferAttribute(new Float32Array(cloudSeed), 1));

  const uniforms = {
    uTime: { value: 0 },
    uCloudAtlas: { value: cloudAtlas },
    uDenseOpacity: { value: DEFAULT_VISUAL_SETTINGS.denseClouds },
    uNebulaScale: { value: DEFAULT_VISUAL_SETTINGS.nebulaScale },
  };

  const mat = new THREE.ShaderMaterial({
    vertexShader: DENSE_CLOUD_VERTEX_SHADER,
    fragmentShader: DENSE_CLOUD_FRAGMENT_SHADER,
    uniforms,
    blending: THREE.NormalBlending,
    depthWrite: false,
    transparent: true,
  });

  const mesh = new THREE.Mesh(geom, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 1;

  // Pack (x, y, z, floor(occlRadius * 10) + alpha) into 24 vec4s for STAR_VERTEX_SHADER occlusion
  const occlusionRadii = new Float32Array(DENSE_CLOUD_SLOTS);
  const starUniformsVec: THREE.Vector4[] = [];
  for (let i = 0; i < DENSE_CLOUD_SLOTS; i++) {
    if (i < cloudSize.length) {
      // Match visual dense cloud body (feathered beyond ~0.78 of billboard radius)
      occlusionRadii[i] = cloudSize[i] * 0.78;
      starUniformsVec.push(new THREE.Vector4(cloudPos[i * 3], cloudPos[i * 3 + 1], cloudPos[i * 3 + 2], 0));
    } else {
      occlusionRadii[i] = 0;
      starUniformsVec.push(new THREE.Vector4(0, 0, 0, 0));
    }
  }

  const syncStarOcclusion = () => {
    const arr = alphaAttr.array as Float32Array;
    for (let i = 0; i < DENSE_CLOUD_SLOTS; i++) {
      if (i < cloudSize.length) {
        const a = THREE.MathUtils.clamp(arr[i], 0, 0.99);
        starUniformsVec[i].w = Math.floor(occlusionRadii[i] * 10) + a;
      } else {
        starUniformsVec[i].w = 0;
      }
    }
  };
  syncStarOcclusion();

  return {
    mesh,
    alphaAttr,
    baseAlphas,
    cloudTopics: new Int32Array(cloudTopics),
    occlusionRadii,
    starUniformsVec,
    uniforms,
    syncStarOcclusion,
  };
}

interface StarFilamentLayer {
  lines: THREE.LineSegments;
  uniforms: {
    uTime: { value: number };
    uFade: { value: number };
  };
  updateGeometry(starId: number, neighbors: number[], trail: number[]): void;
}

function buildStarFilaments(data: GalaxyData): StarFilamentLayer {
  const MAX_NEIGHBORS = 6;
  const NEIGHBOR_SEGS = 16;
  const MAX_TRAIL_SEGS = 8;
  const TRAIL_SEGS = 12;
  const maxVerts = MAX_NEIGHBORS * NEIGHBOR_SEGS * 2 + MAX_TRAIL_SEGS * TRAIL_SEGS * 2;

  const pos = new Float32Array(maxVerts * 3);
  const col = new Float32Array(maxVerts * 3);
  const tArr = new Float32Array(maxVerts);
  const alphaArr = new Float32Array(maxVerts);
  const kindArr = new Float32Array(maxVerts);

  const posAttr = new THREE.BufferAttribute(pos, 3);
  const colAttr = new THREE.BufferAttribute(col, 3);
  const tAttr = new THREE.BufferAttribute(tArr, 1);
  const alphaAttr = new THREE.BufferAttribute(alphaArr, 1);
  const kindAttr = new THREE.BufferAttribute(kindArr, 1);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", posAttr);
  geom.setAttribute("aColor", colAttr);
  geom.setAttribute("aT", tAttr);
  geom.setAttribute("aAlpha", alphaAttr);
  geom.setAttribute("aKind", kindAttr);
  geom.setDrawRange(0, 0);

  const uniforms = {
    uTime: { value: 0 },
    uFade: { value: 0 },
  };

  const mat = new THREE.ShaderMaterial({
    vertexShader: FILAMENT_VERTEX_SHADER,
    fragmentShader: FILAMENT_FRAGMENT_SHADER,
    uniforms,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    transparent: true,
  });

  const lines = new THREE.LineSegments(geom, mat);
  lines.frustumCulled = false;
  lines.visible = false;
  lines.renderOrder = 1;

  const p0 = new THREE.Vector3();
  const p1 = new THREE.Vector3();
  const ctrl = new THREE.Vector3();
  const delta = new THREE.Vector3();
  const perp = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);
  const c0 = new THREE.Color();
  const c1 = new THREE.Color();
  const cMix = new THREE.Color();
  const white = new THREE.Color(0xffffff);
  const trailColor = new THREE.Color("#f5e2c4");

  const writeArc = (
    vStart: number,
    aIdx: number,
    bIdx: number,
    segs: number,
    colorA: THREE.Color,
    colorB: THREE.Color,
    alpha: number,
    kind: number,
    bowScale: number,
  ): number => {
    p0.set(data.positions[aIdx * 3], data.positions[aIdx * 3 + 1], data.positions[aIdx * 3 + 2]);
    p1.set(data.positions[bIdx * 3], data.positions[bIdx * 3 + 1], data.positions[bIdx * 3 + 2]);
    delta.subVectors(p1, p0);
    const dist = delta.length();
    perp.crossVectors(delta, up);
    if (perp.lengthSq() < 1e-4) perp.set(1, 0, 0);
    perp.normalize();
    perp.y += 0.35;
    perp.normalize();

    const bow = Math.min(dist * bowScale, 1.8);
    ctrl.addVectors(p0, p1).multiplyScalar(0.5).addScaledVector(perp, bow);

    let v = vStart;
    for (let s = 0; s < segs; s++) {
      const t0 = s / segs;
      const t1 = (s + 1) / segs;
      const u0 = 1 - t0;
      const u1 = 1 - t1;

      pos[v * 3] = u0 * u0 * p0.x + 2 * u0 * t0 * ctrl.x + t0 * t0 * p1.x;
      pos[v * 3 + 1] = u0 * u0 * p0.y + 2 * u0 * t0 * ctrl.y + t0 * t0 * p1.y;
      pos[v * 3 + 2] = u0 * u0 * p0.z + 2 * u0 * t0 * ctrl.z + t0 * t0 * p1.z;
      cMix.lerpColors(colorA, colorB, t0);
      col[v * 3] = cMix.r;
      col[v * 3 + 1] = cMix.g;
      col[v * 3 + 2] = cMix.b;
      tArr[v] = t0;
      alphaArr[v] = alpha;
      kindArr[v] = kind;
      v++;

      pos[v * 3] = u1 * u1 * p0.x + 2 * u1 * t1 * ctrl.x + t1 * t1 * p1.x;
      pos[v * 3 + 1] = u1 * u1 * p0.y + 2 * u1 * t1 * ctrl.y + t1 * t1 * p1.y;
      pos[v * 3 + 2] = u1 * u1 * p0.z + 2 * u1 * t1 * ctrl.z + t1 * t1 * p1.z;
      cMix.lerpColors(colorA, colorB, t1);
      col[v * 3] = cMix.r;
      col[v * 3 + 1] = cMix.g;
      col[v * 3 + 2] = cMix.b;
      tArr[v] = t1;
      alphaArr[v] = alpha;
      kindArr[v] = kind;
      v++;
    }
    return v;
  };

  const updateGeometry = (starId: number, neighbors: number[], trail: number[]) => {
    let v = 0;
    const baseHex = getTopicColor(data.topicIds[starId]);
    c0.set(baseHex).lerp(white, 0.35);

    const nCount = Math.min(neighbors.length, MAX_NEIGHBORS);
    for (let i = 0; i < nCount; i++) {
      const nb = neighbors[i];
      c1.set(getTopicColor(data.topicIds[nb]));
      // Filament #0 leads to the primary "Next nearby star" target — brightest
      const alpha = i === 0 ? 0.84 : Math.max(0.32, 0.62 - (i - 1) * 0.075);
      v = writeArc(v, starId, nb, NEIGHBOR_SEGS, c0, c1, alpha, 0, 0.09);
    }

    // Subtle exploration breadcrumb trail connecting previously stepped stars
    const segCount = Math.min(Math.max(0, trail.length - 1), MAX_TRAIL_SEGS);
    const startOffset = trail.length - 1 - segCount;
    for (let i = 0; i < segCount; i++) {
      const a = trail[startOffset + i];
      const b = trail[startOffset + i + 1];
      const recency = (i + 1) / segCount;
      const alpha = 0.22 + recency * 0.38;
      v = writeArc(v, a, b, TRAIL_SEGS, trailColor, trailColor, alpha, 1, 0.07);
    }

    geom.setDrawRange(0, v);
    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;
    tAttr.needsUpdate = true;
    alphaAttr.needsUpdate = true;
    kindAttr.needsUpdate = true;
  };

  return { lines, uniforms, updateGeometry };
}

export function createGalaxyScene(container: HTMLElement, data: GalaxyData): GalaxyScene {
  let viewW = container.clientWidth || window.innerWidth;
  let viewH = container.clientHeight || window.innerHeight;
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);

  const renderer = new THREE.WebGLRenderer({
    antialias: false,
    alpha: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(viewW, viewH);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = DEFAULT_VISUAL_SETTINGS.exposure;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();

  const initAspect = viewW / Math.max(viewH, 1);
  const initPull = initAspect < 0.9 ? THREE.MathUtils.clamp(0.9 / Math.max(initAspect, 0.42), 1, 1.55) : 1;
  const camera = new THREE.PerspectiveCamera(48, initAspect, 0.5, 1200);
  camera.position.copy(INTRO_START_POS).multiplyScalar(initPull);

  const composerTarget = new THREE.WebGLRenderTarget(
    Math.floor(viewW * pixelRatio),
    Math.floor(viewH * pixelRatio),
    { type: THREE.HalfFloatType },
  );
  const composer = new EffectComposer(renderer, composerTarget);
  composer.setPixelRatio(pixelRatio);
  composer.setSize(viewW, viewH);
  composer.addPass(new RenderPass(scene, camera));
  const bloomPass = new MipBloomPass(
    Math.floor(viewW * pixelRatio),
    Math.floor(viewH * pixelRatio),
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
  controls.maxDistance = initAspect < 0.9 ? 360 : 280;
  controls.target.copy(OVERVIEW_TARGET);

  // Layer 1: Pre-baked deep-space cosmic skybox cubemap (1024 on desktop, 512 on compact screens)
  const skyCubeSize = Math.max(viewW, viewH) * pixelRatio >= 1600 ? 1024 : 512;
  const cosmicSky = buildCosmicSky(renderer, skyCubeSize);
  scene.add(cosmicSky.mesh);

  // Layer 2: Distant deep-field background stars + gentle mid-disc dust motes
  const bgStars = buildBackgroundStars(pixelRatio);
  scene.add(bgStars.points);

  // Layer 3: Constellation gas clouds + cosmic bridge rivers + dark molecular dust clouds + asteroids
  const cloudAtlas = bakeCloudAtlas(renderer);
  const bridgeArcs = computeBridgeArcs(data);

  const nebula = buildNebulaClouds(data, cloudAtlas);
  scene.add(nebula.mesh);

  const bridgeGas = buildBridgeGasClouds(bridgeArcs, cloudAtlas);
  scene.add(bridgeGas.mesh);

  const darkClouds = buildDarkDustClouds(data, bridgeArcs, cloudAtlas);
  scene.add(darkClouds.mesh);

  const denseClouds = buildDenseClouds(data, bridgeArcs, cloudAtlas);
  scene.add(denseClouds.mesh);

  const bridgeDust = buildBridgeDust(bridgeArcs, pixelRatio);
  scene.add(bridgeDust.points);

  const asteroids = buildAsteroidBelt(bridgeArcs);
  scene.add(asteroids.mesh);

  // Layer 4: Optional drawn bridge lines (0 by default) + interactive star filaments on selection
  const bridges = buildMacroBridges(bridgeArcs);
  scene.add(bridges.lines);

  const filaments = buildStarFilaments(data);
  scene.add(filaments.lines);

  // Layer 5: Single-draw-call Noa starfield + 2-level CSR 3D spatial index
  const { count, topicIds, topicScores } = data;
  const spatial = createSpatialIndex(data.positions);
  const colors = new Float32Array(count * 3);
  const sizes = new Float32Array(count);
  const baseAlphas = new Float32Array(count);
  const alphas = new Float32Array(count);
  const seeds = new Float32Array(count);
  const indices = new Float32Array(count);
  const tmpColor = new THREE.Color();
  const starHsl = { h: 0, s: 0, l: 0 };

  for (let i = 0; i < count; i++) {
    const topicId = topicIds[i];
    const seed = hash01(i);
    seeds[i] = seed;
    indices[i] = i;

    tmpColor.set(getTopicColor(topicId));
    if (topicId >= 0) {
      // Slightly enrich chroma so dense additive star clusters keep vibrant hues under ACESFilmic
      tmpColor.getHSL(starHsl);
      tmpColor.setHSL(starHsl.h, Math.min(1, starHsl.s * 1.24 + 0.06), starHsl.l * 0.94);
    }
    colors[i * 3] = tmpColor.r;
    colors[i * 3 + 1] = tmpColor.g;
    colors[i * 3 + 2] = tmpColor.b;

    if (topicId === -1) {
      sizes[i] = 2.0 + seed * 1.2;
      baseAlphas[i] = 0.26;
    } else {
      const score = Math.min(1, Math.max(0, topicScores[i]));
      sizes[i] = 3.2 + score * 5.0;
      baseAlphas[i] = 0.62 + score * 0.34;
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
    uDenseClouds: { value: denseClouds.starUniformsVec },
    uDenseOcclusion: { value: DEFAULT_VISUAL_SETTINGS.denseClouds },
    uDenseScale: { value: DEFAULT_VISUAL_SETTINGS.nebulaScale },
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
  let baseLineOpacity = DEFAULT_VISUAL_SETTINGS.lineOpacity;
  let selectedIdx = -1;
  let activeNeighbors: number[] = [];
  let starTrail: number[] = [];
  let filamentFadeTarget = 0;
  let bridgeDimFactor = 1;
  let targetViewOffsetY = 0;
  let currentViewOffsetY = 0;
  let appliedViewOffsetY = 0;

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
    const dist = viewW <= 760 ? 19 : 16;
    const targetPos = p.clone().addScaledVector(dir, dist).add(new THREE.Vector3(0, 1.8, 0));
    flyTo(targetPos, p, 1300);
  };

  const flyToCluster = (cluster: Cluster) => {
    const center = new THREE.Vector3(cluster.x, cluster.y, cluster.z);
    const outward =
      center.lengthSq() > 1 ? center.clone().normalize() : new THREE.Vector3(0, 0.3, 1);
    const dist = viewW < viewH ? 64 : 52;
    const targetPos = center
      .clone()
      .addScaledVector(outward, dist)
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
    flyTo(getOverviewPos(viewW / Math.max(viewH, 1)), OVERVIEW_TARGET, 1400);
  };

  const setVerticalViewOffset = (offsetPx: number) => {
    targetViewOffsetY = offsetPx;
  };

  // Picking via 2-level CSR 3D spatial grid (< 0.1 ms/frame vs linear 100k raycast)
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  const pick = (ndcX: number, ndcY: number): PickResult => {
    pointer.set(ndcX, ndcY);
    raycaster.setFromCamera(pointer, camera);

    const originHits = raycaster.intersectObject(originHitSphere, false);
    if (originHits.length > 0) return { kind: "origin" };

    const camDist = camera.position.distanceTo(controls.target);
    const threshold = THREE.MathUtils.clamp(camDist * 0.014, 1.0, 2.5);
    const bestIdx = spatial.pickRay(raycaster.ray, threshold, currentMatchMask);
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

  const findNearestNeighbors = (
    starId: number,
    k: number,
    visited?: Set<number>,
  ): number[] => spatial.findNearest(starId, k, topicIds, currentMatchMask, visited);

  const setSelectedIndex = (index: number, visited?: Set<number>) => {
    starUniforms.uSelectedIndex.value = index;
    if (index < 0 || index >= count) {
      selectedIdx = -1;
      activeNeighbors = [];
      starTrail = [];
      filamentFadeTarget = 0;
      return;
    }

    // Extend breadcrumb trail when stepping to a connected neighbor; reset on distant jumps
    if (selectedIdx >= 0 && activeNeighbors.includes(index)) {
      if (starTrail[starTrail.length - 1] !== index) {
        starTrail.push(index);
        if (starTrail.length > 9) starTrail.shift();
      }
    } else {
      starTrail = [index];
    }

    selectedIdx = index;
    activeNeighbors = findNearestNeighbors(index, 6, visited);
    filaments.updateGeometry(index, activeNeighbors, starTrail);
    filaments.lines.visible = true;
    filamentFadeTarget = 1;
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

    // Emphasize macro semantic bridges connected to the active constellation and dim others
    const ba = bridges.alphaAttr.array as Float32Array;
    const edgeCount = bridges.edgeTopicsA.length;
    for (let e = 0; e < edgeCount; e++) {
      const touches =
        activeTopicId !== null &&
        (bridges.edgeTopicsA[e] === activeTopicId || bridges.edgeTopicsB[e] === activeTopicId);
      const mult = activeTopicId === null ? 1.0 : touches ? 1.85 : 0.08;
      const start = e * bridges.vertsPerEdge;
      const end = start + bridges.vertsPerEdge;
      for (let v = start; v < end; v++) {
        ba[v] = bridges.baseAlphas[v] * mult;
      }
    }
    bridges.alphaAttr.needsUpdate = true;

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

    // Emphasize physical cosmic bridge rivers, dust streams, and asteroid debris tied to active cluster
    const updatePairLayer = (
      attr: THREE.BufferAttribute,
      base: Float32Array,
      tA: Int32Array,
      tB: Int32Array,
      hitMult: number,
      missMult: number,
    ) => {
      const dst = attr.array as Float32Array;
      for (let i = 0; i < base.length; i++) {
        const touches = activeTopicId !== null && (tA[i] === activeTopicId || tB[i] === activeTopicId);
        const mult = activeTopicId === null ? 1.0 : touches ? hitMult : missMult;
        dst[i] = base[i] * mult;
      }
      attr.needsUpdate = true;
    };
    updatePairLayer(bridgeGas.alphaAttr, bridgeGas.baseAlphas, bridgeGas.topicsA, bridgeGas.topicsB, 1.55, 0.12);
    updatePairLayer(bridgeDust.alphaAttr, bridgeDust.baseAlphas, bridgeDust.topicsA, bridgeDust.topicsB, 1.45, 0.12);
    updatePairLayer(asteroids.alphaAttr, asteroids.baseAlphas, asteroids.topicsA, asteroids.topicsB, 1.15, 0.22);

    // Dim unrelated dense dust banks and sync star extinction when filtering to one constellation
    const da = denseClouds.alphaAttr.array as Float32Array;
    for (let i = 0; i < denseClouds.cloudTopics.length; i++) {
      const mult =
        activeTopicId === null
          ? 1.0
          : denseClouds.cloudTopics[i] === activeTopicId
            ? 1.0
            : 0.16;
      da[i] = denseClouds.baseAlphas[i] * mult;
    }
    denseClouds.alphaAttr.needsUpdate = true;
    denseClouds.syncStarOcclusion();
  };

  const setConstellationsVisible = (visible: boolean) => {
    bridges.lines.visible = visible;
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
    bridgeGas.uniforms.uNebulaOpacity.value = s.bridgeClouds;
    bridgeGas.uniforms.uNebulaScale.value = s.nebulaScale;
    bridgeDust.uniforms.uDustOpacity.value = s.bridgeDust;
    asteroids.uniforms.uAsteroidOpacity.value = s.asteroids;
    darkClouds.uniforms.uDarkOpacity.value = s.darkClouds;
    darkClouds.uniforms.uNebulaScale.value = s.nebulaScale;
    denseClouds.uniforms.uDenseOpacity.value = s.denseClouds;
    denseClouds.uniforms.uNebulaScale.value = s.nebulaScale;
    starUniforms.uDenseOcclusion.value = s.denseClouds;
    starUniforms.uDenseScale.value = s.nebulaScale;
    cosmicSky.uniforms.uSkyBrightness.value = s.skyBrightness;
    bgStars.uniforms.uBgOpacity.value = s.bgStarsOpacity;
    baseLineOpacity = s.lineOpacity;
    bridges.uniforms.uOpacity.value = baseLineOpacity * bridgeDimFactor;

    renderer.toneMappingExposure = s.exposure;
  };

  const findNearestInConstellation = (starId: number, visited: Set<number>): number => {
    if (starId === selectedIdx && activeNeighbors.length > 0 && !visited.has(activeNeighbors[0])) {
      return activeNeighbors[0];
    }
    const nearest = findNearestNeighbors(starId, 1, visited);
    return nearest.length > 0 ? nearest[0] : (starId + 1) % count;
  };

  const update = (elapsedSec: number, nowMs: number) => {
    starUniforms.uTime.value = elapsedSec;
    originUniforms.uTime.value = elapsedSec;
    bgStars.uniforms.uTime.value = elapsedSec;
    nebula.uniforms.uTime.value = elapsedSec;
    bridgeGas.uniforms.uTime.value = elapsedSec;
    bridgeDust.uniforms.uTime.value = elapsedSec;
    asteroids.uniforms.uTime.value = elapsedSec;
    darkClouds.uniforms.uTime.value = elapsedSec;
    denseClouds.uniforms.uTime.value = elapsedSec;
    bridges.uniforms.uTime.value = elapsedSec;
    filaments.uniforms.uTime.value = elapsedSec;
    originUniforms.uHovered.value += (originHoveredTarget - originUniforms.uHovered.value) * 0.14;

    // Smoothly blossom interactive star filaments on selection and step macro bridges back
    filaments.uniforms.uFade.value += (filamentFadeTarget - filaments.uniforms.uFade.value) * 0.11;
    if (filamentFadeTarget === 0 && filaments.uniforms.uFade.value < 0.005) {
      filaments.uniforms.uFade.value = 0;
      filaments.lines.visible = false;
    }
    const bridgeDimTarget = selectedIdx >= 0 ? 0.35 : 1.0;
    bridgeDimFactor += (bridgeDimTarget - bridgeDimFactor) * 0.09;
    bridges.uniforms.uOpacity.value = baseLineOpacity * bridgeDimFactor;

    const originDist = camera.position.length();
    originUniforms.uScale.value = THREE.MathUtils.clamp(originDist * 0.085, 4.2, 13.5);

    if (flight) {
      const t = Math.min(1, (nowMs - flight.startTime) / flight.durationMs);
      const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      camera.position.lerpVectors(flight.startPos, flight.endPos, ease);
      controls.target.lerpVectors(flight.startTarget, flight.endTarget, ease);
      if (t >= 1) flight = null;
    }

    // Smooth vertical frustum shift on mobile so selected stars sit cleanly above the bottom card
    currentViewOffsetY += (targetViewOffsetY - currentViewOffsetY) * 0.14;
    if (Math.abs(currentViewOffsetY - appliedViewOffsetY) > 0.25) {
      if (Math.abs(currentViewOffsetY) < 0.3 && targetViewOffsetY === 0) {
        currentViewOffsetY = 0;
        appliedViewOffsetY = 0;
        camera.clearViewOffset();
      } else {
        appliedViewOffsetY = currentViewOffsetY;
        camera.setViewOffset(viewW, viewH, 0, appliedViewOffsetY, viewW, viewH);
      }
    }

    controls.update();
  };

  const render = () => {
    composer.render();
  };

  const resize = () => {
    viewW = container.clientWidth || window.innerWidth;
    viewH = container.clientHeight || window.innerHeight;
    const pr = Math.min(window.devicePixelRatio || 1, 2);
    const aspect = viewW / Math.max(viewH, 1);
    controls.maxDistance = aspect < 0.9 ? 360 : 280;
    if (appliedViewOffsetY !== 0) {
      camera.setViewOffset(viewW, viewH, 0, appliedViewOffsetY, viewW, viewH);
    } else {
      camera.aspect = aspect;
      camera.updateProjectionMatrix();
    }
    renderer.setPixelRatio(pr);
    renderer.setSize(viewW, viewH);
    composer.setPixelRatio(pr);
    composer.setSize(viewW, viewH);
    starUniforms.uPixelRatio.value = pr;
    bgStars.uniforms.uPixelRatio.value = pr;
    bridgeDust.uniforms.uPixelRatio.value = pr;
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
    setVerticalViewOffset,
    findNearestInConstellation,
  };
}
