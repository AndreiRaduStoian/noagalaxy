export interface Star {
  id: number;
  url: string;
  domain: string;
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
  bloomStrength: number;
  bloomRadius: number;
  bloomThreshold: number;
  bloomKnee: number;
  bloomCap: number;
  exposure: number;
}

export const DEFAULT_VISUAL_SETTINGS: VisualSettings = {
  sizeScale: 0.9,
  maxPointSize: 20,
  coreSharpness: 52,
  coreBrightness: 1.35,
  haloStrength: 0.22,
  haloFalloff: 6.5,
  coreWhite: 0.72,
  bloomStrength: 0.42,
  bloomRadius: 1.15,
  bloomThreshold: 0.68,
  bloomKnee: 0.45,
  bloomCap: 1.5,
  exposure: 1.1,
};
