import type { Cluster } from "./types";

export const UNASSIGNED_COLOR = "#7b8db0";

export const CELESTIAL_PALETTE = [
  "#f3d598", // warm gold
  "#f0a8ba", // soft rose
  "#9ad6eb", // ice cyan
  "#c6b2ea", // lavender
  "#f3dfc1", // champagne
  "#98b4f0", // periwinkle
  "#f2be96", // warm peach
  "#8fd3c1", // sage-teal
  "#ee9d8b", // soft coral
  "#e7c37c", // antique amber
  "#b5a5e3", // misty violet
  "#a6cae8", // glacier blue
];

// Optional human-readable names per topic_id (falls back to formatted keywords if omitted)
export const CLUSTER_NAME_OVERRIDES: Record<number, string> = {
  0: "Everyday Stories",
  1: "Hotsjietonia",
  2: "Club Brugge & Football",
  3: "Television & Media",
  4: "Milestones & Years",
  5: "News & Competition",
  6: "Ixta Noa & Care",
  7: "Design & Craft",
  8: "Bevers & Adventure",
  9: "Violin & Orchestra",
  10: "Voices & Guides",
  11: "Fragrance & Cacharel",
};

export function getTopicColor(topicId: number): string {
  if (topicId < 0) return UNASSIGNED_COLOR;
  return CELESTIAL_PALETTE[topicId % CELESTIAL_PALETTE.length];
}

export function getClusterDisplayName(cluster: Cluster): string {
  const override = CLUSTER_NAME_OVERRIDES[cluster.topic_id];
  if (override) return override;
  const words = cluster.label
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 2)
    .map((s) => s.charAt(0).toUpperCase() + s.slice(1));
  return words.join(" · ") || `Constellation ${cluster.topic_id + 1}`;
}
