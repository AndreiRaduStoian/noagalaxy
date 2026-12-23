import "./style.css";
import type { DebugPanel } from "./debug";
import { createGalaxyScene, getOverviewPos, OVERVIEW_TARGET } from "./scene";
import type { Cluster, GalaxyData, PickResult, Star } from "./types";
import { createPreloader, createUI } from "./ui";

interface StarManifest {
  starCount: number;
  chunkSize: number;
  chunks: string[];
}

interface InitialPayload {
  data: GalaxyData;
  preloadedStars: (Star | null)[] | null;
}

function decodeStarMeta(buf: ArrayBuffer, expectedCount: number): {
  topicIds: Int8Array;
  topicScores: Float32Array;
} | null {
  if (buf.byteLength !== expectedCount * 2) return null;
  const raw = new Uint8Array(buf);
  const signed = new Int8Array(buf);
  const topicIds = new Int8Array(expectedCount);
  const topicScores = new Float32Array(expectedCount);
  for (let i = 0; i < expectedCount; i++) {
    topicIds[i] = signed[i * 2];
    topicScores[i] = raw[i * 2 + 1] / 255;
  }
  return { topicIds, topicScores };
}

async function fetchStarChunks(
  onChunk: (chunk: Star[], done: number, total: number) => void,
): Promise<void> {
  const manifestRes = await fetch("/data/manifest.json");
  const isJson = (manifestRes.headers.get("content-type") ?? "").includes("application/json");
  if (manifestRes.ok && isJson) {
    const manifest = (await manifestRes.json()) as StarManifest;
    const total = manifest.chunks.length;
    let done = 0;
    await Promise.all(
      manifest.chunks.map(async (name) => {
        const res = await fetch(`/data/${name}`);
        if (!res.ok) throw new Error(`Could not fetch /data/${name}.`);
        const chunk = (await res.json()) as Star[];
        done++;
        onChunk(chunk, done, total);
      }),
    );
    return;
  }

  const legacyRes = await fetch("/data/stars.json");
  if (!legacyRes.ok) throw new Error("Could not fetch galaxy stars from /data/.");
  const all = (await legacyRes.json()) as Star[];
  onChunk(all, 1, 1);
}

async function loadInitialPayload(setStatus: (text: string) => void): Promise<InitialPayload> {
  // Fast path: fetch ~1.4 MB of binary geometry + metadata for instant 3D first-paint
  const [posRes, metaRes, clustersRes] = await Promise.all([
    fetch("/data/positions.bin"),
    fetch("/data/star_meta.bin"),
    fetch("/data/clusters.json"),
  ]);

  if (!posRes.ok || !clustersRes.ok) {
    throw new Error("Could not fetch galaxy assets from /data/.");
  }

  const [posBuf, clusters] = await Promise.all([
    posRes.arrayBuffer(),
    clustersRes.json() as Promise<Cluster[]>,
  ]);
  const positions = new Float32Array(posBuf);
  const count = positions.length / 3;

  if (metaRes.ok) {
    const metaBuf = await metaRes.arrayBuffer();
    const decoded = decodeStarMeta(metaBuf, count);
    if (decoded) {
      return {
        data: {
          count,
          positions,
          topicIds: decoded.topicIds,
          topicScores: decoded.topicScores,
          clusters,
        },
        preloadedStars: null,
      };
    }
  }

  // Legacy snapshot fallback (no star_meta.bin): stream chunks with progress indicator first
  setStatus("Loading star charts…");
  const stars: (Star | null)[] = new Array(count).fill(null);
  const topicIds = new Int8Array(count);
  const topicScores = new Float32Array(count);
  await fetchStarChunks((chunk, done, total) => {
    setStatus(`Loading star charts ${done}/${total}…`);
    for (let i = 0; i < chunk.length; i++) {
      const s = chunk[i];
      if (s.id >= 0 && s.id < count) {
        stars[s.id] = s;
        topicIds[s.id] = s.topic_id;
        topicScores[s.id] = s.topic_score;
      }
    }
  });

  return {
    data: { count, positions, topicIds, topicScores, clusters },
    preloadedStars: stars,
  };
}

function buildHaystack(s: Star): string {
  return `${s.domain}\n${s.title ?? ""}\n${s.snippet}\n${s.url}`.toLowerCase();
}

async function bootstrap(): Promise<void> {
  const app = document.getElementById("app");
  if (!app) throw new Error("Missing #app container");

  const preloader = createPreloader(app);

  let payload: InitialPayload;
  try {
    payload = await loadInitialPayload((text) => preloader.setStatus(text));
  } catch (err) {
    preloader.setStatus(err instanceof Error ? err.message : "Failed to load galaxy data.");
    return;
  }

  const { data } = payload;
  const starCount = data.count;
  const stars: (Star | null)[] = payload.preloadedStars ?? new Array<Star | null>(starCount).fill(null);
  let starsFullyLoaded = payload.preloadedStars !== null;
  let streamSuffix = starsFullyLoaded ? "" : "loading details…";

  const clusterMap = new Map<number, Cluster>(
    data.clusters.map((c) => [c.topic_id, c]),
  );

  // Lazy search index: saves ~35 MB RAM and startup CPU until the user actually searches
  let searchHaystacks: (string | null)[] | null = null;
  const ensureHaystacks = () => {
    if (searchHaystacks !== null) return;
    searchHaystacks = new Array<string | null>(starCount).fill(null);
    for (let i = 0; i < starCount; i++) {
      const s = stars[i];
      if (s) searchHaystacks[i] = buildHaystack(s);
    }
  };

  // Reusable mask to avoid allocating per search keystroke
  const filterMask = new Uint8Array(starCount);

  const scene = createGalaxyScene(app, data);
  const canvas = scene.renderer.domElement;

  let debugPanel: DebugPanel | null = null;
  if (import.meta.env.DEV) {
    import("./debug").then(({ createDebugPanel }) => {
      debugPanel = createDebugPanel(app, (settings) => scene.setVisualSettings(settings));
    });
  }

  let activeTopicId: number | null = null;
  let searchQuery = "";
  let searchDebounceId: number | null = null;
  let selectedStarIdx = -1;
  let cardNeedsHydration = false;
  let bestMatchIdx = -1;
  let lastVisibleCount = starCount;
  const visitedStars = new Set<number>();

  const ui = createUI(
    app,
    data.clusters,
    starCount,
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
      onSearchFocus() {
        ensureHaystacks();
      },
      onSearchChange(query) {
        const normalized = query.trim().toLowerCase();
        if (searchDebounceId !== null) {
          window.clearTimeout(searchDebounceId);
          searchDebounceId = null;
        }
        if (normalized === "") {
          searchQuery = "";
          recomputeFilter();
          return;
        }
        searchDebounceId = window.setTimeout(() => {
          searchDebounceId = null;
          searchQuery = normalized;
          recomputeFilter();
        }, 150);
      },
      onSearchSubmit() {
        if (searchDebounceId !== null) {
          window.clearTimeout(searchDebounceId);
          searchDebounceId = null;
          const input = app.querySelector(".search-input") as HTMLInputElement | null;
          if (input) {
            searchQuery = input.value.trim().toLowerCase();
            recomputeFilter();
          }
        }
        if (bestMatchIdx >= 0) {
          selectStar(bestMatchIdx);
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
    preloader.dismiss,
  );

  if (streamSuffix) {
    ui.setCount(starCount, starCount, streamSuffix);
  }

  function recomputeFilter(): void {
    const hasSearch = searchQuery.length > 0;
    const hasFilter = activeTopicId !== null || hasSearch;
    if (!hasFilter) {
      bestMatchIdx = -1;
      lastVisibleCount = starCount;
      scene.applyFilter(null, null);
      ui.setCount(starCount, starCount, streamSuffix || undefined);
      ui.setSearchMeta(null);
      return;
    }

    if (hasSearch) ensureHaystacks();

    let matchCount = 0;
    let topIdx = -1;
    let topScore = -1;
    const haystacks = searchHaystacks;
    const { topicIds, topicScores } = data;

    for (let i = 0; i < starCount; i++) {
      let ok = activeTopicId === null || topicIds[i] === activeTopicId;
      if (ok && hasSearch) {
        const h = haystacks ? haystacks[i] : null;
        ok = h !== null && h.includes(searchQuery);
      }
      filterMask[i] = ok ? 1 : 0;
      if (ok) {
        matchCount++;
        const sc = topicScores[i];
        if (sc > topScore) {
          topScore = sc;
          topIdx = i;
        }
      }
    }

    bestMatchIdx = topIdx;
    lastVisibleCount = matchCount;
    scene.applyFilter(filterMask, activeTopicId);
    ui.setCount(matchCount, starCount, streamSuffix || undefined);
    ui.setSearchMeta(hasSearch ? matchCount : null);
  }

  let viewportW = app.clientWidth || window.innerWidth;
  let viewportH = app.clientHeight || window.innerHeight;

  function syncMobileViewOffset(): void {
    scene.setVerticalViewOffset(ui.getMobileCardShiftPx(viewportW, viewportH));
  }

  function selectStar(index: number): void {
    if (ui.isLetterOpen()) ui.closeLetter();
    selectedStarIdx = index;
    visitedStars.add(index);
    scene.setSelectedIndex(index, visitedStars);
    scene.setAutoRotateLocked(true);
    scene.flyToStar(index);
    ui.hideTooltip();
    const star = stars[index];
    cardNeedsHydration = star === null;
    const topicId = data.topicIds[index];
    ui.showStarCard(star, clusterMap.get(topicId), topicId);
    syncMobileViewOffset();
  }

  function clearSelection(): void {
    selectedStarIdx = -1;
    cardNeedsHydration = false;
    visitedStars.clear();
    scene.setSelectedIndex(-1);
    ui.hideStarCard();
    syncMobileViewOffset();
    if (!ui.isLetterOpen()) scene.setAutoRotateLocked(false);
  }

  function openOriginLetter(): void {
    selectedStarIdx = -1;
    visitedStars.clear();
    scene.setSelectedIndex(-1);
    ui.hideStarCard();
    syncMobileViewOffset();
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
    const { topicIds, topicScores } = data;
    const pool: number[] = [];
    for (let i = 0; i < starCount; i++) {
      if (i === selectedStarIdx) continue;
      const tid = topicIds[i];
      if (activeTopicId !== null && tid !== activeTopicId) continue;
      if (tid >= 0 && topicScores[i] >= 0.45 && (starsFullyLoaded || stars[i] !== null)) {
        pool.push(i);
      }
    }

    if (pool.length === 0) {
      for (let i = 0; i < starCount; i++) {
        if (i === selectedStarIdx) continue;
        if (activeTopicId !== null && topicIds[i] !== activeTopicId) continue;
        pool.push(i);
      }
    }

    if (pool.length === 0) return;
    const pickIdx = pool[Math.floor(Math.random() * pool.length)];
    selectStar(pickIdx);
  }

  // Stream stars_*.json chunks quietly in the background after 3D first-paint
  if (!starsFullyLoaded) {
    fetchStarChunks((chunk, done, total) => {
      for (let i = 0; i < chunk.length; i++) {
        const s = chunk[i];
        if (s.id >= 0 && s.id < starCount) {
          stars[s.id] = s;
          if (searchHaystacks !== null) searchHaystacks[s.id] = buildHaystack(s);
        }
      }

      starsFullyLoaded = done >= total;
      streamSuffix = starsFullyLoaded ? "" : `loading details ${done}/${total}`;
      ui.setCount(lastVisibleCount, starCount, streamSuffix || undefined);

      // Populate currently open star card automatically if it was waiting on this chunk
      if (cardNeedsHydration && selectedStarIdx >= 0 && stars[selectedStarIdx] !== null) {
        cardNeedsHydration = false;
        const topicId = data.topicIds[selectedStarIdx];
        ui.showStarCard(stars[selectedStarIdx], clusterMap.get(topicId), topicId);
        syncMobileViewOffset();
      }
      if (searchQuery.length > 0) {
        recomputeFilter();
      }
    }).catch((err) => {
      console.error("Background star chunk stream failed:", err);
      streamSuffix = "";
      ui.setCount(lastVisibleCount, starCount);
    });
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
      const s = stars[hit.index];
      ui.showTooltip(
        clientX,
        clientY,
        s ?? { pendingTopicId: data.topicIds[hit.index] },
        clusterMap,
      );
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

  window.addEventListener("resize", () => {
    viewportW = app.clientWidth || window.innerWidth;
    viewportH = app.clientHeight || window.innerHeight;
    ui.invalidateLabelSizes();
    scene.resize();
    syncMobileViewOffset();
  });

  // Intro camera glide after binary metadata loads
  ui.hidePreloader();
  scene.flyTo(getOverviewPos(viewportW / Math.max(viewportH, 1)), OVERVIEW_TARGET, 2000);

  const startMs = performance.now();
  const animate = (nowMs: number) => {
    requestAnimationFrame(animate);
    const elapsedSec = (nowMs - startMs) * 0.001;
    scene.update(elapsedSec, nowMs);
    scene.render();
    debugPanel?.updateCamera(scene.camera.position, scene.controls.target);
    ui.updateClusterLabels(scene.camera, viewportW, viewportH, activeTopicId, selectedStarIdx >= 0);
  };
  requestAnimationFrame(animate);
}

bootstrap();
