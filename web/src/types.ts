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

export interface ClusterLink {
  target: number;
  similarity: number;
}

export interface Cluster {
  topic_id: number;
  label: string;
  count: number;
  x: number;
  y: number;
  z: number;
  links?: ClusterLink[];
}

export interface GalaxyData {
  count: number;
  positions: Float32Array;
  topicIds: Int8Array;
  topicScores: Float32Array;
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
  bridgeClouds: number;
  bridgeDust: number;
  asteroids: number;
  darkClouds: number;
  denseClouds: number;
  skyBrightness: number;
  bgStarsOpacity: number;
  lineOpacity: number;
  exposure: number;
}

// Calibrated for 100k stars: preserves rich 24-constellation hues without additive whiteout
export const DEFAULT_VISUAL_SETTINGS: VisualSettings = {
  sizeScale: 0.82,
  maxPointSize: 20,
  coreSharpness: 46,
  coreBrightness: 0.58,
  haloStrength: 0.03,
  haloFalloff: 6.5,
  coreWhite: 0.26,
  spikeStrength: 0.34,
  bloomStrength: 0.82,
  bloomRadius: 1.4,
  bloomThreshold: 1.38,
  bloomKnee: 0.62,
  bloomCap: 1.25,
  nebulaOpacity: 1.05,
  nebulaScale: 0.95,
  bridgeClouds: 1.15,
  bridgeDust: 1.0,
  asteroids: 1.0,
  darkClouds: 1.05,
  denseClouds: 1.0,
  skyBrightness: 0.72,
  bgStarsOpacity: 0.95,
  lineOpacity: 0.0,
  exposure: 0.96,
};
