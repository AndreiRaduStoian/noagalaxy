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
