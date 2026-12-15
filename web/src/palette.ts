import type { Cluster } from "./types";

export const UNASSIGNED_COLOR = "#7b8db0";

// 24 distinct, harmonious celestial astrophotography hues (no harsh primaries)
export const CELESTIAL_PALETTE = [
  "#f3d598", // 0  warm gold
  "#9ad6eb", // 1  ice cyan
  "#f0a8ba", // 2  soft rose
  "#c6b2ea", // 3  lavender
  "#8fd3c1", // 4  sage-teal
  "#f2be96", // 5  warm peach
  "#98b4f0", // 6  periwinkle
  "#ee9d8b", // 7  soft coral
  "#f3dfc1", // 8  champagne
  "#a6cae8", // 9  glacier blue
  "#d9a6d8", // 10 pale orchid
  "#a9d9a4", // 11 soft celadon
  "#e7c37c", // 12 antique amber
  "#8bc9e0", // 13 cerulean mist
  "#e89db0", // 14 dusty blush
  "#b5a5e3", // 15 misty violet
  "#94d8d4", // 16 pale seafoam
  "#edb385", // 17 apricot glow
  "#92a6e6", // 18 twilight indigo
  "#e5a9a2", // 19 warm rosewood
  "#dce0a8", // 20 starlight chartreuse
  "#8bbcd6", // 21 fjord blue
  "#cfa8c8", // 22 dusty mauve
  "#f0ccad", // 23 sunlit sand
];

// Optional human-readable names per topic_id (falls back to formatted keywords if omitted)
export const CLUSTER_NAME_OVERRIDES: Record<number, string> = {};

export function getTopicColor(topicId: number): string {
  if (topicId < 0) return UNASSIGNED_COLOR;
  return CELESTIAL_PALETTE[topicId % CELESTIAL_PALETTE.length];
}

export function getClusterDisplayName(cluster: Cluster): string {
  const override = CLUSTER_NAME_OVERRIDES[cluster.topic_id];
  if (override) return override;
  const trimmed = cluster.label.trim();
  if (!trimmed) return `Constellation ${cluster.topic_id + 1}`;
  // Curated display names contain no commas — preserve exact capitalization (e.g. "Planet of the Apes")
  if (!trimmed.includes(",")) return trimmed;
  // Legacy fallback for comma-separated c-TF-IDF keyword labels
  const words = trimmed
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 2)
    .map((s) => s.replace(/\b\w/g, (c) => c.toUpperCase()));
  return words.join(" · ") || `Constellation ${cluster.topic_id + 1}`;
}
