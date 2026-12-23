import * as THREE from "three";
import {
  LETTER_EYEBROW,
  LETTER_PARAGRAPHS,
  LETTER_SIGNATURE,
  LETTER_TITLE,
} from "./letter";
import { getClusterDisplayName, getTopicColor } from "./palette";
import type { Cluster, Star } from "./types";

export interface UiCallbacks {
  onResetOverview(): void;
  onSelectCluster(topicId: number | null): void;
  onSearchFocus?(): void;
  onSearchChange(query: string): void;
  onSearchSubmit(): void;
  onDrift(): void;
  onToggleOverlays(visible: boolean): void;
  onDismissCard(): void;
  onNextNearby(): void;
  onCloseLetter(): void;
}

export type TooltipTarget = Star | "origin" | { pendingTopicId: number };

export interface GalaxyUI {
  setCount(visible: number, total: number, suffix?: string): void;
  setActiveCluster(topicId: number | null): void;
  setSearchMeta(matchCount: number | null): void;
  setOverlaysVisible(visible: boolean): void;
  showTooltip(x: number, y: number, target: TooltipTarget, clusterMap: Map<number, Cluster>): void;
  hideTooltip(): void;
  showStarCard(star: Star | null, cluster: Cluster | undefined, fallbackTopicId?: number): void;
  hideStarCard(): void;
  getMobileCardShiftPx(viewportW: number, viewportH: number): number;
  invalidateLabelSizes(): void;
  openLetter(): void;
  closeLetter(): void;
  isLetterOpen(): boolean;
  updateClusterLabels(
    camera: THREE.PerspectiveCamera,
    width: number,
    height: number,
    activeTopicId: number | null,
    cardOpen?: boolean,
  ): void;
  hidePreloader(): void;
}

export function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function highlightNoa(snippet: string): string {
  return escapeHtml(snippet).replace(/\bNoa\b/gi, '<mark class="noa-hl">$&</mark>');
}

export function safeHttpUrl(raw: string): string | null {
  try {
    const parsed = new URL(raw);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
    return null;
  } catch {
    return null;
  }
}

function formatDate(raw: string): string {
  if (!raw) return "";
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return raw.slice(0, 10);
  return d.toLocaleDateString("en-US", { year: "numeric", month: "short", day: "numeric" });
}

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text;
}

export interface PreloaderHandle {
  setStatus(text: string): void;
  dismiss(): void;
}

export function createPreloader(root: HTMLElement): PreloaderHandle {
  const el = document.createElement("div");
  el.className = "preloader";
  el.innerHTML = `
    <div class="preloader-inner">
      <svg class="preloader-star" viewBox="0 0 32 32" aria-hidden="true">
        <path d="M16 1 L18.2 13.8 L31 16 L18.2 18.2 L16 31 L13.8 18.2 L1 16 L13.8 13.8 Z"/>
      </svg>
      <p class="preloader-title">Noa</p>
      <p class="preloader-sub">Charting the constellations…</p>
    </div>
  `;
  root.appendChild(el);
  const subEl = el.querySelector(".preloader-sub") as HTMLParagraphElement;

  return {
    setStatus(text: string) {
      subEl.textContent = text;
    },
    dismiss() {
      el.classList.add("is-hidden");
      window.setTimeout(() => el.remove(), 750);
    },
  };
}

export function createUI(
  root: HTMLElement,
  clusters: Cluster[],
  totalStars: number,
  callbacks: UiCallbacks,
  dismissPreloader: () => void,
): GalaxyUI {
  let overlaysVisible = true;
  let drawerOpen = false;
  let letterOpen = false;

  // 2D projected cluster labels layer
  const labelsLayer = document.createElement("div");
  labelsLayer.className = "cluster-labels";
  root.appendChild(labelsLayer);

  interface LabelEntry {
    cluster: Cluster;
    el: HTMLButtonElement;
    vec: THREE.Vector3;
    w: number;
    h: number;
    px: number;
    py: number;
    dist: number;
    scale: number;
    inBounds: boolean;
    priority: number;
    vis: number;
    shown: boolean;
  }

  const labelEls: LabelEntry[] = [];
  for (const cluster of clusters) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cluster-label";
    btn.style.setProperty("--cluster-color", getTopicColor(cluster.topic_id));

    const dot = document.createElement("span");
    dot.className = "cluster-label-dot";
    const name = document.createElement("span");
    name.textContent = getClusterDisplayName(cluster);
    btn.append(dot, name);

    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      callbacks.onSelectCluster(cluster.topic_id);
    });
    labelsLayer.appendChild(btn);
    labelEls.push({
      cluster,
      el: btn,
      vec: new THREE.Vector3(cluster.x, cluster.y, cluster.z),
      w: 0,
      h: 0,
      px: 0,
      py: 0,
      dist: 0,
      scale: 1,
      inBounds: false,
      priority: 0,
      vis: 0,
      shown: false,
    });
  }

  let labelsNeedMeasure = true;
  let lastMeasuredMobile: boolean | null = null;
  const measureLabelSizes = () => {
    for (const item of labelEls) {
      item.w = item.el.offsetWidth || 96;
      item.h = item.el.offsetHeight || 24;
    }
    labelsNeedMeasure = false;
  };
  const sortedLabels = [...labelEls];
  const placedRects: { x0: number; y0: number; x1: number; y1: number }[] = [];

  // Top-left title & live counter
  const header = document.createElement("header");
  header.className = "hud-header";
  const titleBtn = document.createElement("button");
  titleBtn.type = "button";
  titleBtn.className = "brand-btn";
  titleBtn.title = "Reset to galaxy overview";

  const titleEl = document.createElement("h1");
  titleEl.className = "brand-title";
  titleEl.textContent = "Noa";

  const countEl = document.createElement("span");
  countEl.className = "brand-count";
  countEl.textContent = `${totalStars.toLocaleString()} stars`;

  titleBtn.append(titleEl, countEl);
  titleBtn.addEventListener("click", () => callbacks.onResetOverview());
  header.appendChild(titleBtn);
  root.appendChild(header);

  // Desktop hover tooltip
  const tooltip = document.createElement("div");
  tooltip.className = "star-tooltip";
  tooltip.setAttribute("aria-hidden", "true");
  root.appendChild(tooltip);

  // Star Preview Card
  const card = document.createElement("aside");
  card.className = "star-card";
  card.setAttribute("aria-live", "polite");
  card.innerHTML = `
    <div class="star-card-top">
      <div class="star-card-badge">
        <span class="star-card-dot"></span>
        <span class="star-card-cluster"></span>
      </div>
      <button type="button" class="icon-close star-card-close" aria-label="Close preview">&times;</button>
    </div>
    <div class="star-card-meta">
      <span class="star-card-domain"></span>
      <span class="star-card-sep" aria-hidden="true">·</span>
      <time class="star-card-date"></time>
    </div>
    <p class="star-card-snippet"></p>
    <div class="star-card-actions">
      <a class="btn-primary star-card-visit" target="_blank" rel="noopener noreferrer">Visit page <span aria-hidden="true">↗</span></a>
      <button type="button" class="btn-ghost star-card-next">Next nearby star <span aria-hidden="true">→</span></button>
    </div>
  `;
  root.appendChild(card);

  const cardDot = card.querySelector(".star-card-dot") as HTMLSpanElement;
  const cardCluster = card.querySelector(".star-card-cluster") as HTMLSpanElement;
  const cardDomain = card.querySelector(".star-card-domain") as HTMLSpanElement;
  const cardSep = card.querySelector(".star-card-sep") as HTMLSpanElement;
  const cardDate = card.querySelector(".star-card-date") as HTMLTimeElement;
  const cardSnippet = card.querySelector(".star-card-snippet") as HTMLParagraphElement;
  const cardVisit = card.querySelector(".star-card-visit") as HTMLAnchorElement;
  const cardClose = card.querySelector(".star-card-close") as HTMLButtonElement;
  const cardNext = card.querySelector(".star-card-next") as HTMLButtonElement;

  cardClose.addEventListener("click", () => callbacks.onDismissCard());
  cardNext.addEventListener("click", () => callbacks.onNextNearby());

  // Bottom-center Control Dock + expandable Constellation Drawer
  const dockWrap = document.createElement("div");
  dockWrap.className = "dock-wrap";

  const drawer = document.createElement("div");
  drawer.className = "cluster-drawer";
  drawer.setAttribute("aria-label", "Filter by constellation");

  const drawerButtons = new Map<number | null, HTMLButtonElement>();
  const makeDrawerItem = (topicId: number | null, label: string, count: number, color: string) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "drawer-item";
    if (topicId === null) btn.classList.add("is-active");

    const dot = document.createElement("span");
    dot.className = "drawer-dot";
    dot.style.background = color;

    const name = document.createElement("span");
    name.className = "drawer-name";
    name.textContent = label;

    const cnt = document.createElement("span");
    cnt.className = "drawer-count";
    cnt.textContent = count.toLocaleString();

    btn.append(dot, name, cnt);
    btn.addEventListener("click", () => {
      callbacks.onSelectCluster(topicId);
      setDrawerOpen(false);
    });
    drawer.appendChild(btn);
    drawerButtons.set(topicId, btn);
  };

  makeDrawerItem(null, "All constellations", totalStars, "linear-gradient(135deg, #f3d598, #9ad6eb)");
  for (const c of clusters) {
    makeDrawerItem(c.topic_id, getClusterDisplayName(c), c.count, getTopicColor(c.topic_id));
  }

  const dock = document.createElement("div");
  dock.className = "control-dock";
  dock.innerHTML = `
    <label class="search-box">
      <svg class="search-icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
        <circle cx="9" cy="9" r="5.8"/>
        <path d="M13.5 13.5 L17.2 17.2" stroke-linecap="round"/>
      </svg>
      <input type="search" class="search-input" placeholder="Search stars…" autocomplete="off" spellcheck="false" />
      <span class="search-count"></span>
      <button type="button" class="search-clear" aria-label="Clear search">&times;</button>
    </label>
    <span class="dock-divider" aria-hidden="true"></span>
    <button type="button" class="dock-btn dock-drift" title="Jump to a random star">
      <svg class="dock-icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">
        <path d="M10 2.5 L11.7 8.3 L17.5 10 L11.7 11.7 L10 17.5 L8.3 11.7 L2.5 10 L8.3 8.3 Z"/>
      </svg>
      <span class="drift-label-lg">Take me somewhere</span>
      <span class="drift-label-sm">Drift</span>
    </button>
    <button type="button" class="dock-btn dock-clusters" title="Filter constellations" aria-expanded="false">
      <svg class="dock-icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">
        <circle cx="5" cy="6" r="1.8"/><circle cx="14.5" cy="5.5" r="1.8"/><circle cx="11" cy="14.5" r="1.8"/>
        <path d="M6.7 5.9 L12.7 5.6 M13.7 7.1 L11.8 12.9 M6.2 7.4 L9.9 13.1" opacity="0.65"/>
      </svg>
      <span class="dock-clusters-label">Constellations</span>
    </button>
    <button type="button" class="dock-icon-btn dock-overlays is-active" title="Toggle constellation bridges & labels" aria-pressed="true">
      <svg class="dock-icon" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
        <path d="M2.2 10 C4.5 5.8 7.5 4.2 10 4.2 C12.5 4.2 15.5 5.8 17.8 10 C15.5 14.2 12.5 15.8 10 15.8 C7.5 15.8 4.5 14.2 2.2 10 Z"/>
        <circle cx="10" cy="10" r="2.4"/>
      </svg>
    </button>
  `;

  dockWrap.append(drawer, dock);
  root.appendChild(dockWrap);

  const searchInput = dock.querySelector(".search-input") as HTMLInputElement;
  const searchCount = dock.querySelector(".search-count") as HTMLSpanElement;
  const searchClear = dock.querySelector(".search-clear") as HTMLButtonElement;
  const driftBtn = dock.querySelector(".dock-drift") as HTMLButtonElement;
  const clustersBtn = dock.querySelector(".dock-clusters") as HTMLButtonElement;
  const overlaysBtn = dock.querySelector(".dock-overlays") as HTMLButtonElement;

  const setDrawerOpen = (open: boolean) => {
    drawerOpen = open;
    drawer.classList.toggle("is-open", open);
    clustersBtn.setAttribute("aria-expanded", String(open));
    clustersBtn.classList.toggle("is-active", open);
  };

  searchInput.addEventListener("focus", () => {
    callbacks.onSearchFocus?.();
  });

  searchInput.addEventListener("input", () => {
    const q = searchInput.value;
    searchClear.classList.toggle("is-visible", q.length > 0);
    callbacks.onSearchChange(q);
  });

  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      callbacks.onSearchSubmit();
    } else if (e.key === "Escape") {
      searchInput.blur();
    }
  });

  searchClear.addEventListener("click", () => {
    searchInput.value = "";
    searchClear.classList.remove("is-visible");
    callbacks.onSearchChange("");
    searchInput.focus();
  });

  driftBtn.addEventListener("click", () => {
    setDrawerOpen(false);
    callbacks.onDrift();
  });

  clustersBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    setDrawerOpen(!drawerOpen);
  });

  overlaysBtn.addEventListener("click", () => {
    overlaysVisible = !overlaysVisible;
    overlaysBtn.classList.toggle("is-active", overlaysVisible);
    overlaysBtn.setAttribute("aria-pressed", String(overlaysVisible));
    labelsLayer.classList.toggle("is-hidden", !overlaysVisible);
    callbacks.onToggleOverlays(overlaysVisible);
  });

  // Close constellation drawer on outside click
  document.addEventListener("pointerdown", (e) => {
    if (drawerOpen && !dockWrap.contains(e.target as Node)) {
      setDrawerOpen(false);
    }
  });

  // Personal Letter Modal (Origin Easter Egg)
  const modal = document.createElement("div");
  modal.className = "letter-backdrop";
  modal.setAttribute("role", "dialog");
  modal.setAttribute("aria-modal", "true");
  modal.setAttribute("aria-labelledby", "letter-title");

  const modalCard = document.createElement("div");
  modalCard.className = "letter-card";

  const closeModalBtn = document.createElement("button");
  closeModalBtn.type = "button";
  closeModalBtn.className = "icon-close letter-close";
  closeModalBtn.setAttribute("aria-label", "Close letter");
  closeModalBtn.innerHTML = "&times;";
  closeModalBtn.addEventListener("click", () => callbacks.onCloseLetter());

  const eyebrow = document.createElement("p");
  eyebrow.className = "letter-eyebrow";
  eyebrow.textContent = LETTER_EYEBROW;

  const heading = document.createElement("h2");
  heading.id = "letter-title";
  heading.className = "letter-title";
  heading.textContent = LETTER_TITLE;

  const ornament = document.createElement("div");
  ornament.className = "letter-ornament";
  ornament.setAttribute("aria-hidden", "true");
  ornament.innerHTML = `<span></span><i>✦</i><span></span>`;

  const body = document.createElement("div");
  body.className = "letter-body";
  for (const para of LETTER_PARAGRAPHS) {
    const p = document.createElement("p");
    p.textContent = para;
    body.appendChild(p);
  }

  const sig = document.createElement("p");
  sig.className = "letter-signature";
  sig.textContent = LETTER_SIGNATURE;

  modalCard.append(closeModalBtn, eyebrow, heading, ornament, body, sig);
  modal.appendChild(modalCard);
  root.appendChild(modal);

  modal.addEventListener("click", (e) => {
    if (e.target === modal) callbacks.onCloseLetter();
  });

  // Reusable projection vector
  const proj = new THREE.Vector3();

  return {
    setCount(visible, total, suffix) {
      const base =
        visible === total
          ? `${total.toLocaleString()} stars`
          : `${visible.toLocaleString()} / ${total.toLocaleString()} stars`;
      countEl.textContent = suffix ? `${base} · ${suffix}` : base;
    },

    setActiveCluster(topicId) {
      for (const [id, btn] of drawerButtons) {
        btn.classList.toggle("is-active", id === topicId);
      }
      for (const item of labelEls) {
        item.el.classList.toggle("is-selected", topicId === item.cluster.topic_id);
        item.el.classList.toggle("is-dimmed", topicId !== null && topicId !== item.cluster.topic_id);
      }
    },

    setSearchMeta(matchCount) {
      if (matchCount === null) {
        searchCount.textContent = "";
        searchCount.classList.remove("is-visible");
      } else {
        searchCount.textContent = `${matchCount.toLocaleString()}`;
        searchCount.classList.add("is-visible");
      }
    },

    setOverlaysVisible(visible) {
      overlaysVisible = visible;
      overlaysBtn.classList.toggle("is-active", visible);
      overlaysBtn.setAttribute("aria-pressed", String(visible));
      labelsLayer.classList.toggle("is-hidden", !visible);
    },

    showTooltip(x, y, target, clusterMap) {
      tooltip.replaceChildren();
      if (target === "origin") {
        const line = document.createElement("div");
        line.className = "tooltip-origin";
        line.textContent = "✦  0° 0′ 0″";
        tooltip.appendChild(line);
      } else if ("pendingTopicId" in target) {
        const head = document.createElement("div");
        head.className = "tooltip-head";
        const dot = document.createElement("span");
        dot.className = "tooltip-dot";
        dot.style.background = getTopicColor(target.pendingTopicId);
        const cluster = clusterMap.get(target.pendingTopicId);
        const dom = document.createElement("span");
        dom.className = "tooltip-domain";
        dom.textContent = cluster ? getClusterDisplayName(cluster) : "Wandering Star";
        head.append(dot, dom);
        const snip = document.createElement("p");
        snip.className = "tooltip-snippet";
        snip.textContent = "Loading star details…";
        tooltip.append(head, snip);
      } else {
        const head = document.createElement("div");
        head.className = "tooltip-head";
        const dot = document.createElement("span");
        dot.className = "tooltip-dot";
        dot.style.background = getTopicColor(target.topic_id);
        const dom = document.createElement("span");
        dom.className = "tooltip-domain";
        dom.textContent = target.domain;
        head.append(dot, dom);

        const cluster = clusterMap.get(target.topic_id);
        if (cluster) {
          const tag = document.createElement("span");
          tag.className = "tooltip-cluster";
          tag.textContent = getClusterDisplayName(cluster);
          head.appendChild(tag);
        }

        const snip = document.createElement("p");
        snip.className = "tooltip-snippet";
        snip.textContent = truncate(target.snippet, 105);
        tooltip.append(head, snip);
      }

      const pad = 16;
      const tipW = 280;
      const tipH = 92;
      const tx = x + pad + tipW > window.innerWidth ? Math.max(12, x - tipW - pad) : x + pad;
      const ty = y + pad + tipH > window.innerHeight ? Math.max(12, y - tipH - pad) : y + pad;
      tooltip.style.transform = `translate3d(${tx}px, ${ty}px, 0)`;
      tooltip.classList.add("is-visible");
    },

    hideTooltip() {
      tooltip.classList.remove("is-visible");
    },

    showStarCard(star, cluster, fallbackTopicId = -1) {
      const topicId = star ? star.topic_id : fallbackTopicId;
      const color = getTopicColor(topicId);
      cardDot.style.background = color;
      cardDot.style.boxShadow = `0 0 10px ${color}`;
      cardCluster.textContent = cluster ? getClusterDisplayName(cluster) : "Wandering Star";

      if (!star) {
        cardDomain.textContent = "Syncing star catalog…";
        cardDate.textContent = "";
        cardDate.style.display = "none";
        cardSep.style.display = "none";
        cardSnippet.textContent = "Loading page details in the background…";
        cardVisit.removeAttribute("href");
        cardVisit.style.display = "none";
        card.classList.add("is-open");
        return;
      }

      cardDomain.textContent = star.domain;

      const formatted = formatDate(star.date);
      cardDate.textContent = formatted;
      cardDate.style.display = formatted ? "" : "none";
      cardSep.style.display = formatted ? "" : "none";

      cardSnippet.innerHTML = highlightNoa(star.snippet);

      const safeUrl = safeHttpUrl(star.url);
      if (safeUrl) {
        cardVisit.href = safeUrl;
        cardVisit.style.display = "";
      } else {
        cardVisit.removeAttribute("href");
        cardVisit.style.display = "none";
      }

      card.classList.add("is-open");
    },

    hideStarCard() {
      card.classList.remove("is-open");
    },

    getMobileCardShiftPx(viewportW, viewportH) {
      if (viewportW > 760 || !card.classList.contains("is-open")) return 0;
      const bottomPx = parseFloat(window.getComputedStyle(card).bottom) || 66;
      const cardH = card.offsetHeight || 210;
      const cardTop = viewportH - bottomPx - cardH;
      const headerBottom = Math.max(header.getBoundingClientRect().bottom + 10, 68);
      const skyCenterY = (headerBottom + cardTop) * 0.5;
      return Math.max(0, Math.min(viewportH * 0.34, viewportH * 0.5 - skyCenterY));
    },

    invalidateLabelSizes() {
      labelsNeedMeasure = true;
    },

    openLetter() {
      letterOpen = true;
      modal.classList.add("is-open");
    },

    closeLetter() {
      letterOpen = false;
      modal.classList.remove("is-open");
    },

    isLetterOpen() {
      return letterOpen;
    },

    updateClusterLabels(camera, width, height, activeTopicId, cardOpen = false) {
      if (!overlaysVisible) return;

      const isMobile = width <= 760;
      if (labelsNeedMeasure || lastMeasuredMobile !== isMobile) {
        measureLabelSizes();
        lastMeasuredMobile = isMobile;
      }

      const hideAllForMobileCard = isMobile && cardOpen;
      const padX = isMobile ? 12 : 4;
      const padY = isMobile ? 12 : 3;
      const edgePad = isMobile ? 6 : 4;
      const topSafe = isMobile ? 14 : 12;
      const bottomSafe = height - (isMobile ? 72 : 84);
      const brandRight = isMobile ? 156 : 196;
      const brandBottom = isMobile ? 74 : 88;
      const isPortrait = width < height;
      const farStart = isPortrait ? 235 : 175;
      const farEnd = isPortrait ? 350 : 275;
      const scaleNear = isPortrait ? 130 : 75;
      const scaleFar = isPortrait ? 330 : 250;

      // Pass 1: project all clusters and apply 3D perspective distance scaling
      for (const item of labelEls) {
        proj.copy(item.vec).project(camera);
        item.px = (proj.x * 0.5 + 0.5) * width;
        item.py = (-proj.y * 0.5 + 0.5) * height;
        item.dist = camera.position.distanceTo(item.vec);

        const isActive = activeTopicId !== null && activeTopicId === item.cluster.topic_id;
        const tScale = THREE.MathUtils.clamp((item.dist - scaleNear) / (scaleFar - scaleNear), 0, 1);
        const distScale = THREE.MathUtils.lerp(1.0, 0.62, tScale);
        item.scale = isActive ? Math.max(distScale, 0.94) : distScale;

        const hw = item.w * item.scale * 0.5;
        const hh = item.h * item.scale * 0.5;
        const hitsBrand = item.px - hw < brandRight && item.py - hh < brandBottom;
        const offEdge =
          proj.z > 1 ||
          item.px - hw < edgePad ||
          item.px + hw > width - edgePad ||
          item.py - hh < topSafe ||
          item.py + hh > bottomSafe;

        item.inBounds = !hideAllForMobileCard && !offEdge && !hitsBrand;

        const countNorm = Math.min(1, item.cluster.count / 5200);
        const distNorm = 1 - Math.min(1, item.dist / 320);
        item.priority = isActive
          ? 100
          : countNorm * 0.55 + distNorm * 0.45 + (item.shown ? 0.16 : 0);
      }

      // Pass 2: greedy 2D AABB decluttering using scaled pill sizes so labels never pile up
      sortedLabels.sort((a, b) => b.priority - a.priority);
      placedRects.length = 0;

      for (const item of sortedLabels) {
        let targetOpacity = 0;
        let placed = false;
        const isActive = activeTopicId !== null && activeTopicId === item.cluster.topic_id;

        if (item.inBounds) {
          const hw = item.w * item.scale * 0.5 + padX;
          const hh = item.h * item.scale * 0.5 + padY;
          const x0 = item.px - hw;
          const y0 = item.py - hh;
          const x1 = item.px + hw;
          const y1 = item.py + hh;

          let overlaps = false;
          for (let i = 0; i < placedRects.length; i++) {
            const r = placedRects[i];
            if (x0 < r.x1 && x1 > r.x0 && y0 < r.y1 && y1 > r.y0) {
              overlaps = true;
              break;
            }
          }

          if (!overlaps) {
            placed = true;
            placedRects.push({ x0, y0, x1, y1 });
            const nearFade = THREE.MathUtils.smoothstep(item.dist, 16, 40);
            const farFade = 1 - THREE.MathUtils.smoothstep(item.dist, farStart, farEnd) * 0.48;
            targetOpacity = nearFade * farFade * (isMobile ? 0.84 : 0.88);
            if (activeTopicId !== null && !isActive) {
              targetOpacity *= 0.25;
            }
          }
        }

        item.shown = placed && targetOpacity > 0.12;
        item.vis += (targetOpacity - item.vis) * 0.22;
        if (item.vis < 0.004 && targetOpacity === 0) item.vis = 0;

        if (item.vis > 0) {
          item.el.style.transform = `translate3d(${item.px.toFixed(1)}px, ${item.py.toFixed(1)}px, 0) translate(-50%, -50%) scale(${item.scale.toFixed(3)})`;
          item.el.style.zIndex = isActive
            ? "501"
            : String(Math.max(1, Math.round(500 - Math.min(490, item.dist))));
        }
        item.el.style.opacity = item.vis.toFixed(3);
        item.el.style.pointerEvents = item.vis > 0.2 ? "auto" : "none";
      }
    },

    hidePreloader: dismissPreloader,
  };
}
