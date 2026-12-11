import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { MipBloomPass } from "./bloom";
import { getTopicColor } from "./palette";
import {
  ORIGIN_FRAGMENT_SHADER,
  ORIGIN_VERTEX_SHADER,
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

function makeCosmicBackdrop(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const grad = ctx.createRadialGradient(
    size * 0.5,
    size * 0.48,
    size * 0.04,
    size * 0.5,
    size * 0.5,
    size * 0.72,
  );
  grad.addColorStop(0, "#050914");
  grad.addColorStop(0.45, "#03050c");
  grad.addColorStop(1, "#080b18");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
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

    const top = members
      .filter((m) => m.dist <= maxR)
      .sort((a, b) => b.score - a.score)
      .slice(0, 7)
      .map((m) => m.idx);

    if (top.length < 2) continue;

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
    opacity: 0.14,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  return {
    lines: new THREE.LineSegments(geom, mat),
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
  renderer.toneMappingExposure = 1.1;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = makeCosmicBackdrop();

  const camera = new THREE.PerspectiveCamera(48, width / height, 0.5, 900);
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

  // Build single-draw-call starfield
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
  scene.add(starPoints);

  // Constellation MST lines
  const { lines: constellationLines, baseColors: lineBaseColors, vertexTopics } =
    buildConstellationLines(data);
  scene.add(constellationLines);

  // Origin (0, 0, 0) Easter-egg star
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
    const outward = center.lengthSq() > 1 ? center.clone().normalize() : new THREE.Vector3(0, 0.3, 1);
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

  // Picking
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

    // Prefer visible (non-dimmed) hits, then closest to ray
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

    bloomPass.strength = s.bloomStrength;
    bloomPass.radius = s.bloomRadius;
    bloomPass.threshold = s.bloomThreshold;
    bloomPass.knee = s.bloomKnee;
    bloomPass.cap = s.bloomCap;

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

    // Fallback if all stars in constellation were visited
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
    originUniforms.uHovered.value += (originHoveredTarget - originUniforms.uHovered.value) * 0.14;

    // Keep origin star subtly luminous at distance and intimate up close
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
