export interface Star {
  id: number;
  url: string;
  domain: string;
  title?: string;
  lang: string;
  date: string;
  snippet: string;
  topic_id: number;
  topic_score: number;
}

export interface Cluster {
  topic_id: number;
  label: string;
  count: number;
  x: number;
  y: number;
  z: number;
}

export interface GalaxyData {
  positions: Float32Array;
  stars: Star[];
  clusters: Cluster[];
}

export type PickResult = { kind: "origin" } | { kind: "star"; index: number } | null;

export interface VisualSettings {
  sizeScale: number;
  maxPointSize: number;
  coreSharpness: number;
  coreBrightness: number;
  haloStrength: number;
  haloFalloff: number;
  coreWhite: number;
  spikeStrength: number;
  bloomStrength: number;
  bloomRadius: number;
  bloomThreshold: number;
  bloomKnee: number;
  bloomCap: number;
  nebulaOpacity: number;
  nebulaScale: number;
  skyBrightness: number;
  bgStarsOpacity: number;
  lineOpacity: number;
  exposure: number;
}

// Seeded from nice_blooming_save.json + calibrated atmosphere defaults
export const DEFAULT_VISUAL_SETTINGS: VisualSettings = {
  sizeScale: 1,
  maxPointSize: 20,
  coreSharpness: 46,
  coreBrightness: 1.35,
  haloStrength: 0.22,
  haloFalloff: 6.5,
  coreWhite: 0.72,
  spikeStrength: 0.34,
  bloomStrength: 1.32,
  bloomRadius: 2.4,
  bloomThreshold: 0.24,
  bloomKnee: 0.75,
  bloomCap: 2.7,
  nebulaOpacity: 1.0,
  nebulaScale: 1.0,
  skyBrightness: 1.0,
  bgStarsOpacity: 1.0,
  lineOpacity: 0.14,
  exposure: 1,
};
