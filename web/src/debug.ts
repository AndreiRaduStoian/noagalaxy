import type * as THREE from "three";
import { DEFAULT_VISUAL_SETTINGS, type VisualSettings } from "./types";

interface KnobDef {
  key: keyof VisualSettings;
  label: string;
  min: number;
  max: number;
  step: number;
  group: "Stars" | "Bloom" | "Atmosphere" | "Tone";
}

const KNOBS: KnobDef[] = [
  { key: "sizeScale", label: "Star size", min: 0.35, max: 2.0, step: 0.05, group: "Stars" },
  { key: "maxPointSize", label: "Max zoom px", min: 8, max: 40, step: 1, group: "Stars" },
  { key: "coreSharpness", label: "Core sharpness", min: 10, max: 120, step: 2, group: "Stars" },
  { key: "coreBrightness", label: "Core brightness", min: 0.5, max: 3.0, step: 0.05, group: "Stars" },
  { key: "haloStrength", label: "Star halo", min: 0.0, max: 0.8, step: 0.02, group: "Stars" },
  { key: "haloFalloff", label: "Halo tightness", min: 2.5, max: 12.0, step: 0.25, group: "Stars" },
  { key: "coreWhite", label: "Core white mix", min: 0.0, max: 1.0, step: 0.02, group: "Stars" },
  { key: "spikeStrength", label: "Hero star spikes", min: 0.0, max: 1.0, step: 0.02, group: "Stars" },

  { key: "bloomStrength", label: "Bloom strength", min: 0.0, max: 2.5, step: 0.02, group: "Bloom" },
  { key: "bloomRadius", label: "Bloom radius", min: 0.3, max: 3.2, step: 0.05, group: "Bloom" },
  { key: "bloomThreshold", label: "Bloom threshold", min: 0.0, max: 1.8, step: 0.02, group: "Bloom" },
  { key: "bloomKnee", label: "Bloom soft knee", min: 0.05, max: 1.0, step: 0.05, group: "Bloom" },
  { key: "bloomCap", label: "Cluster bloom cap", min: 0.3, max: 6.0, step: 0.1, group: "Bloom" },

  { key: "nebulaOpacity", label: "Gas clouds", min: 0.0, max: 2.5, step: 0.05, group: "Atmosphere" },
  { key: "nebulaScale", label: "Cloud scale", min: 0.5, max: 2.2, step: 0.05, group: "Atmosphere" },
  { key: "bridgeClouds", label: "Bridge gas rivers", min: 0.0, max: 2.5, step: 0.05, group: "Atmosphere" },
  { key: "bridgeDust", label: "Bridge dust stream", min: 0.0, max: 2.5, step: 0.05, group: "Atmosphere" },
  { key: "asteroids", label: "Asteroid debris", min: 0.0, max: 2.5, step: 0.05, group: "Atmosphere" },
  { key: "darkClouds", label: "Dark dust clouds", min: 0.0, max: 2.0, step: 0.05, group: "Atmosphere" },
  { key: "denseClouds", label: "Dense dust banks", min: 0.0, max: 2.0, step: 0.05, group: "Atmosphere" },
  { key: "skyBrightness", label: "Cosmic sky", min: 0.0, max: 2.5, step: 0.05, group: "Atmosphere" },
  { key: "bgStarsOpacity", label: "Deep-field stars", min: 0.0, max: 2.0, step: 0.05, group: "Atmosphere" },
  { key: "lineOpacity", label: "Bridge lines", min: 0.0, max: 0.6, step: 0.01, group: "Atmosphere" },

  { key: "exposure", label: "Exposure", min: 0.5, max: 2.0, step: 0.05, group: "Tone" },
];

export interface DebugPanel {
  toggle(): void;
  setOpen(open: boolean): void;
  updateCamera(pos: THREE.Vector3, target: THREE.Vector3): void;
}

export function createDebugPanel(
  root: HTMLElement,
  onChange: (settings: VisualSettings) => void,
): DebugPanel {
  const state: VisualSettings = { ...DEFAULT_VISUAL_SETTINGS };
  let isOpen = new URLSearchParams(window.location.search).has("debug");

  const panel = document.createElement("aside");
  panel.className = "debug-panel";
  if (isOpen) panel.classList.add("is-open");

  // Keep slider drags & scroll isolated from OrbitControls
  panel.addEventListener("pointerdown", (e) => e.stopPropagation());
  panel.addEventListener("wheel", (e) => e.stopPropagation());

  const header = document.createElement("div");
  header.className = "debug-head";
  header.innerHTML = `
    <span class="debug-title">Visual Tuning <kbd>D</kbd></span>
    <button type="button" class="icon-close debug-close" aria-label="Close tuning panel">&times;</button>
  `;
  panel.appendChild(header);

  const body = document.createElement("div");
  body.className = "debug-body";

  // Live camera telemetry box for finding exact overview / intro landing coordinates
  const camBox = document.createElement("div");
  camBox.className = "debug-cam";
  camBox.innerHTML = `
    <div class="debug-cam-head">
      <span class="debug-group">Camera</span>
      <button type="button" class="debug-cam-copy">Copy cam</button>
    </div>
    <div class="debug-cam-row"><span>Pos</span><code class="debug-cam-pos">0.0, 0.0, 0.0</code></div>
    <div class="debug-cam-row"><span>Target</span><code class="debug-cam-target">0.0, 0.0, 0.0</code></div>
    <div class="debug-cam-row"><span>Dist</span><code class="debug-cam-dist">0.0</code></div>
  `;
  const camPosEl = camBox.querySelector(".debug-cam-pos") as HTMLElement;
  const camTargetEl = camBox.querySelector(".debug-cam-target") as HTMLElement;
  const camDistEl = camBox.querySelector(".debug-cam-dist") as HTMLElement;
  const camCopyBtn = camBox.querySelector(".debug-cam-copy") as HTMLButtonElement;

  let lastPos = [0, 0, 0];
  let lastTarget = [0, 0, 0];
  let lastDist = 0;

  const fmtVec = (v: number[]) => `${v[0].toFixed(1)}, ${v[1].toFixed(1)}, ${v[2].toFixed(1)}`;
  camCopyBtn.addEventListener("click", async () => {
    const snippet = [
      `export const OVERVIEW_POS = new THREE.Vector3(${fmtVec(lastPos)});`,
      `export const OVERVIEW_TARGET = new THREE.Vector3(${fmtVec(lastTarget)});`,
      `// dist: ${lastDist.toFixed(1)}`,
    ].join("\n");
    try {
      await navigator.clipboard.writeText(snippet);
      camCopyBtn.textContent = "Copied!";
    } catch {
      console.log(snippet);
      camCopyBtn.textContent = "Logged";
    }
    window.setTimeout(() => {
      camCopyBtn.textContent = "Copy cam";
    }, 1200);
  });
  body.appendChild(camBox);

  const inputs = new Map<keyof VisualSettings, { input: HTMLInputElement; val: HTMLSpanElement }>();
  let currentGroup = "";

  for (const knob of KNOBS) {
    if (knob.group !== currentGroup) {
      currentGroup = knob.group;
      const groupTitle = document.createElement("div");
      groupTitle.className = "debug-group";
      groupTitle.textContent = knob.group;
      body.appendChild(groupTitle);
    }

    const row = document.createElement("label");
    row.className = "debug-row";

    const top = document.createElement("div");
    top.className = "debug-row-top";

    const name = document.createElement("span");
    name.textContent = knob.label;

    const val = document.createElement("span");
    val.className = "debug-val";
    val.textContent = formatVal(state[knob.key], knob.step);

    const input = document.createElement("input");
    input.type = "range";
    input.min = String(knob.min);
    input.max = String(knob.max);
    input.step = String(knob.step);
    input.value = String(state[knob.key]);

    input.addEventListener("input", () => {
      const next = Number(input.value);
      state[knob.key] = next;
      val.textContent = formatVal(next, knob.step);
      onChange({ ...state });
    });

    top.append(name, val);
    row.append(top, input);
    body.appendChild(row);
    inputs.set(knob.key, { input, val });
  }

  panel.appendChild(body);

  const footer = document.createElement("div");
  footer.className = "debug-foot";

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "debug-action";
  copyBtn.textContent = "Copy JSON";
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(state, null, 2));
      copyBtn.textContent = "Copied!";
      window.setTimeout(() => {
        copyBtn.textContent = "Copy JSON";
      }, 1400);
    } catch {
      console.log(JSON.stringify(state, null, 2));
      copyBtn.textContent = "Logged to console";
      window.setTimeout(() => {
        copyBtn.textContent = "Copy JSON";
      }, 1400);
    }
  });

  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "debug-action";
  resetBtn.textContent = "Reset";
  resetBtn.addEventListener("click", () => {
    Object.assign(state, DEFAULT_VISUAL_SETTINGS);
    for (const knob of KNOBS) {
      const entry = inputs.get(knob.key);
      if (!entry) continue;
      entry.input.value = String(state[knob.key]);
      entry.val.textContent = formatVal(state[knob.key], knob.step);
    }
    onChange({ ...state });
  });

  footer.append(copyBtn, resetBtn);
  panel.appendChild(footer);
  root.appendChild(panel);

  const setOpen = (open: boolean) => {
    isOpen = open;
    panel.classList.toggle("is-open", isOpen);
  };

  const toggle = () => setOpen(!isOpen);

  header.querySelector(".debug-close")?.addEventListener("click", () => setOpen(false));

  window.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key.toLowerCase() !== "d") return;
    const active = document.activeElement as HTMLElement | null;
    if (active?.tagName === "TEXTAREA") return;
    if (active?.tagName === "INPUT" && (active as HTMLInputElement).type !== "range") return;
    e.preventDefault();
    toggle();
  });

  const updateCamera = (pos: THREE.Vector3, target: THREE.Vector3) => {
    lastPos = [pos.x, pos.y, pos.z];
    lastTarget = [target.x, target.y, target.z];
    lastDist = pos.distanceTo(target);
    if (!isOpen) return;
    camPosEl.textContent = fmtVec(lastPos);
    camTargetEl.textContent = fmtVec(lastTarget);
    camDistEl.textContent = lastDist.toFixed(1);
  };

  return { toggle, setOpen, updateCamera };
}

function formatVal(v: number, step: number): string {
  const decimals = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
  return v.toFixed(decimals);
}
