import "./style.css";
import { createDebugPanel } from "./debug";
import { createGalaxyScene, OVERVIEW_POS, OVERVIEW_TARGET } from "./scene";
import type { Cluster, GalaxyData, PickResult, Star } from "./types";
import { createPreloader, createUI } from "./ui";

interface StarManifest {
  starCount: number;
  chunkSize: number;
  chunks: string[];
}

async function loadStars(): Promise<Star[]> {
  const manifestRes = await fetch("/data/manifest.json");
  const isJson = (manifestRes.headers.get("content-type") ?? "").includes("application/json");
  if (manifestRes.ok && isJson) {
    const manifest = (await manifestRes.json()) as StarManifest;
    const chunkArrays = await Promise.all(
      manifest.chunks.map(async (name) => {
        const res = await fetch(`/data/${name}`);
        if (!res.ok) throw new Error(`Could not fetch /data/${name}.`);
        return (await res.json()) as Star[];
      }),
    );
    const stars: Star[] = [];
    for (const chunk of chunkArrays) {
      for (let i = 0; i < chunk.length; i++) stars.push(chunk[i]);
    }
    return stars;
  }

  const legacyRes = await fetch("/data/stars.json");
  if (!legacyRes.ok) throw new Error("Could not fetch galaxy stars from /data/.");
  return (await legacyRes.json()) as Star[];
}

async function loadGalaxyData(): Promise<GalaxyData> {
  const [posRes, clustersRes, stars] = await Promise.all([
    fetch("/data/positions.bin"),
    fetch("/data/clusters.json"),
    loadStars(),
  ]);

  if (!posRes.ok || !clustersRes.ok) {
    throw new Error("Could not fetch galaxy assets from /data/.");
  }

  const [posBuf, clusters] = await Promise.all([
    posRes.arrayBuffer(),
    clustersRes.json() as Promise<Cluster[]>,
  ]);

  return {
    positions: new Float32Array(posBuf),
    stars,
    clusters,
  };
}

async function bootstrap(): Promise<void> {
  const app = document.getElementById("app");
  if (!app) throw new Error("Missing #app container");

  const dismissPreloader = createPreloader(app);

  let data: GalaxyData;
  try {
    data = await loadGalaxyData();
  } catch (err) {
    const sub = app.querySelector(".preloader-sub");
    if (sub) {
      sub.textContent =
        err instanceof Error ? err.message : "Failed to load galaxy data.";
    }
    return;
  }

  const clusterMap = new Map<number, Cluster>(
    data.clusters.map((c) => [c.topic_id, c]),
  );
  const searchHaystacks = data.stars.map((s) =>
    `${s.domain}\n${s.snippet}\n${s.url}`.toLowerCase(),
  );

  const scene = createGalaxyScene(app, data);
  const canvas = scene.renderer.domElement;

  createDebugPanel(app, (settings) => scene.setVisualSettings(settings));

  let activeTopicId: number | null = null;
  let searchQuery = "";
  let selectedStarIdx = -1;
  let matchingIndices: number[] = [];
  const visitedStars = new Set<number>();

  const ui = createUI(
    app,
    data.clusters,
    data.stars.length,
    {
      onResetOverview() {
        clearSelection();
        if (activeTopicId !== null) {
          activeTopicId = null;
          ui.setActiveCluster(null);
          recomputeFilter();
        }
        scene.resetCamera();
      },
      onSelectCluster(topicId) {
        if (topicId !== null && topicId === activeTopicId) {
          const cluster = clusterMap.get(topicId);
          if (cluster) scene.flyToCluster(cluster);
          return;
        }
        activeTopicId = topicId;
        ui.setActiveCluster(topicId);
        recomputeFilter();
        if (topicId === null) {
          scene.resetCamera();
        } else {
          const cluster = clusterMap.get(topicId);
          if (cluster) scene.flyToCluster(cluster);
        }
      },
      onSearchChange(query) {
        searchQuery = query.trim().toLowerCase();
        recomputeFilter();
      },
      onSearchSubmit() {
        if (matchingIndices.length > 0) {
          selectStar(matchingIndices[0]);
        }
      },
      onDrift() {
        driftRandom();
      },
      onToggleOverlays(visible) {
        scene.setConstellationsVisible(visible);
      },
      onDismissCard() {
        clearSelection();
      },
      onNextNearby() {
        if (selectedStarIdx < 0) return;
        const nextIdx = scene.findNearestInConstellation(selectedStarIdx, visitedStars);
        selectStar(nextIdx);
      },
      onCloseLetter() {
        closeOriginLetter();
      },
    },
    dismissPreloader,
  );

  function recomputeFilter(): void {
    const hasFilter = activeTopicId !== null || searchQuery.length > 0;
    if (!hasFilter) {
      matchingIndices = [];
      scene.applyFilter(null, null);
      ui.setCount(data.stars.length, data.stars.length);
      ui.setSearchMeta(null);
      return;
    }

    const mask = new Uint8Array(data.stars.length);
    const matches: number[] = [];
    for (let i = 0; i < data.stars.length; i++) {
      const star = data.stars[i];
      if (activeTopicId !== null && star.topic_id !== activeTopicId) continue;
      if (searchQuery && !searchHaystacks[i].includes(searchQuery)) continue;
      mask[i] = 1;
      matches.push(i);
    }

    matches.sort((a, b) => data.stars[b].topic_score - data.stars[a].topic_score);
    matchingIndices = matches;
    scene.applyFilter(mask, activeTopicId);
    ui.setCount(matches.length, data.stars.length);
    ui.setSearchMeta(searchQuery ? matches.length : null);
  }

  function selectStar(index: number): void {
    if (ui.isLetterOpen()) ui.closeLetter();
    selectedStarIdx = index;
    visitedStars.add(index);
    scene.setSelectedIndex(index, visitedStars);
    scene.setAutoRotateLocked(true);
    scene.flyToStar(index);
    ui.hideTooltip();
    const star = data.stars[index];
    ui.showStarCard(star, clusterMap.get(star.topic_id));
  }

  function clearSelection(): void {
    selectedStarIdx = -1;
    visitedStars.clear();
    scene.setSelectedIndex(-1);
    ui.hideStarCard();
    if (!ui.isLetterOpen()) scene.setAutoRotateLocked(false);
  }

  function openOriginLetter(): void {
    selectedStarIdx = -1;
    scene.setSelectedIndex(-1);
    ui.hideStarCard();
    ui.hideTooltip();
    scene.setAutoRotateLocked(true);
    scene.flyToOrigin();
    ui.openLetter();
  }

  function closeOriginLetter(): void {
    ui.closeLetter();
    if (selectedStarIdx === -1) scene.setAutoRotateLocked(false);
  }

  function driftRandom(): void {
    const pool: number[] = [];
    for (let i = 0; i < data.stars.length; i++) {
      if (i === selectedStarIdx) continue;
      const star = data.stars[i];
      if (activeTopicId !== null && star.topic_id !== activeTopicId) continue;
      if (star.topic_id >= 0 && star.topic_score >= 0.45) {
        pool.push(i);
      }
    }

    if (pool.length === 0) {
      for (let i = 0; i < data.stars.length; i++) {
        if (i === selectedStarIdx) continue;
        if (activeTopicId !== null && data.stars[i].topic_id !== activeTopicId) continue;
        pool.push(i);
      }
    }

    if (pool.length === 0) return;
    const pickIdx = pool[Math.floor(Math.random() * pool.length)];
    selectStar(pickIdx);
  }

  // Pointer picking (rAF-throttled hover on desktop + drag-safe tap on touch & mouse)
  let pointerDown: { x: number; y: number; id: number } | null = null;
  let isDragging = false;
  let pendingHover: { clientX: number; clientY: number } | null = null;
  let hoverRafId = 0;

  const toNdc = (clientX: number, clientY: number): [number, number] => {
    const rect = canvas.getBoundingClientRect();
    return [
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    ];
  };

  const handleHover = () => {
    hoverRafId = 0;
    if (!pendingHover || isDragging || ui.isLetterOpen()) {
      scene.setHovered(null);
      ui.hideTooltip();
      return;
    }
    const { clientX, clientY } = pendingHover;
    pendingHover = null;

    const [nx, ny] = toNdc(clientX, clientY);
    const hit: PickResult = scene.pick(nx, ny);
    scene.setHovered(hit);

    if (hit?.kind === "origin") {
      canvas.style.cursor = "pointer";
      ui.showTooltip(clientX, clientY, "origin", clusterMap);
    } else if (hit?.kind === "star") {
      canvas.style.cursor = "pointer";
      ui.showTooltip(clientX, clientY, data.stars[hit.index], clusterMap);
    } else {
      canvas.style.cursor = "grab";
      ui.hideTooltip();
    }
  };

  canvas.style.cursor = "grab";

  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    if (pointerDown && Math.hypot(e.clientX - pointerDown.x, e.clientY - pointerDown.y) >= 6) {
      isDragging = true;
      canvas.style.cursor = "grabbing";
      ui.hideTooltip();
      scene.setHovered(null);
      return;
    }
    pendingHover = { clientX: e.clientX, clientY: e.clientY };
    if (!hoverRafId) hoverRafId = requestAnimationFrame(handleHover);
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    pointerDown = { x: e.clientX, y: e.clientY, id: e.pointerId };
    isDragging = false;
  });

  canvas.addEventListener("pointerup", (e) => {
    if (!pointerDown || e.pointerId !== pointerDown.id) return;
    const moved = Math.hypot(e.clientX - pointerDown.x, e.clientY - pointerDown.y);
    pointerDown = null;
    isDragging = false;
    canvas.style.cursor = "grab";

    if (moved >= 6) return;

    const [nx, ny] = toNdc(e.clientX, e.clientY);
    const hit = scene.pick(nx, ny);
    if (hit?.kind === "origin") {
      openOriginLetter();
    } else if (hit?.kind === "star") {
      selectStar(hit.index);
    } else {
      clearSelection();
    }
  });

  canvas.addEventListener("pointercancel", () => {
    pointerDown = null;
    isDragging = false;
  });

  canvas.addEventListener("pointerleave", () => {
    pendingHover = null;
    scene.setHovered(null);
    ui.hideTooltip();
  });

  window.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (ui.isLetterOpen()) {
      closeOriginLetter();
    } else if (selectedStarIdx >= 0) {
      clearSelection();
    }
  });

  let viewportW = app.clientWidth || window.innerWidth;
  let viewportH = app.clientHeight || window.innerHeight;
  window.addEventListener("resize", () => {
    viewportW = app.clientWidth || window.innerWidth;
    viewportH = app.clientHeight || window.innerHeight;
    scene.resize();
  });

  // Gentle intro camera glide after data loads
  ui.hidePreloader();
  scene.flyTo(OVERVIEW_POS, OVERVIEW_TARGET, 2000);

  const startMs = performance.now();
  const animate = (nowMs: number) => {
    requestAnimationFrame(animate);
    const elapsedSec = (nowMs - startMs) * 0.001;
    scene.update(elapsedSec, nowMs);
    scene.render();
    ui.updateClusterLabels(scene.camera, viewportW, viewportH, activeTopicId);
  };
  requestAnimationFrame(animate);
}

bootstrap();
