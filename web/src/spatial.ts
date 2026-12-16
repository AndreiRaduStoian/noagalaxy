import type * as THREE from "three";

const NX = 16;
const NY = 10;
const NZ = 16;
const CX = 4;
const CY = 2;
const CZ = 4;
const SX = NX / CX; // 4 fine cells per coarse X block
const SY = NY / CY; // 5 fine cells per coarse Y block
const SZ = NZ / CZ; // 4 fine cells per coarse Z block

export interface SpatialIndex {
  pickRay(ray: THREE.Ray, threshold: number, matchMask: Uint8Array | null): number;
  findNearest(
    starId: number,
    k: number,
    topicIds: Int8Array,
    matchMask: Uint8Array | null,
    visited?: Set<number>,
  ): number[];
}

function rayHitsBox(
  ox: number,
  oy: number,
  oz: number,
  invDx: number,
  invDy: number,
  invDz: number,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
): boolean {
  const tx1 = (minX - ox) * invDx;
  const tx2 = (maxX - ox) * invDx;
  let tmin = tx1 < tx2 ? tx1 : tx2;
  let tmax = tx1 > tx2 ? tx1 : tx2;

  const ty1 = (minY - oy) * invDy;
  const ty2 = (maxY - oy) * invDy;
  const tyMin = ty1 < ty2 ? ty1 : ty2;
  const tyMax = ty1 > ty2 ? ty1 : ty2;
  if (tyMin > tmin) tmin = tyMin;
  if (tyMax < tmax) tmax = tyMax;
  if (tmax < tmin) return false;

  const tz1 = (minZ - oz) * invDz;
  const tz2 = (maxZ - oz) * invDz;
  const tzMin = tz1 < tz2 ? tz1 : tz2;
  const tzMax = tz1 > tz2 ? tz1 : tz2;
  if (tzMin > tmin) tmin = tzMin;
  if (tzMax < tmax) tmax = tzMax;
  return tmax >= tmin && tmax >= 0;
}

export function createSpatialIndex(positions: Float32Array): SpatialIndex {
  const count = positions.length / 3;
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < count; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  // Pad bounds slightly so every star falls strictly inside [0, N-1]
  minX -= 0.5;
  minY -= 0.5;
  minZ -= 0.5;
  maxX += 0.5;
  maxY += 0.5;
  maxZ += 0.5;

  const cellX = Math.max(1e-3, (maxX - minX) / NX);
  const cellY = Math.max(1e-3, (maxY - minY) / NY);
  const cellZ = Math.max(1e-3, (maxZ - minZ) / NZ);
  const invCellX = 1 / cellX;
  const invCellY = 1 / cellY;
  const invCellZ = 1 / cellZ;

  const totalCells = NX * NY * NZ;
  const cellCounts = new Int32Array(totalCells);
  const coarseCounts = new Int32Array(CX * CY * CZ);
  const starCell = new Int32Array(count);

  const cellOf = (x: number, y: number, z: number): [number, number, number] => [
    Math.min(NX - 1, Math.max(0, ((x - minX) * invCellX) | 0)),
    Math.min(NY - 1, Math.max(0, ((y - minY) * invCellY) | 0)),
    Math.min(NZ - 1, Math.max(0, ((z - minZ) * invCellZ) | 0)),
  ];

  // Pass 1: count stars per fine cell & coarse block
  for (let i = 0; i < count; i++) {
    const [gx, gy, gz] = cellOf(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    const cid = (gy * NZ + gz) * NX + gx;
    starCell[i] = cid;
    cellCounts[cid]++;
    const bid = (((gy / SY) | 0) * CZ + ((gz / SZ) | 0)) * CX + ((gx / SX) | 0);
    coarseCounts[bid]++;
  }

  // Pass 2: prefix sum -> flat CSR offsets + packed star index buffer (zero per-cell JS arrays)
  const cellOffsets = new Int32Array(totalCells + 1);
  for (let c = 0; c < totalCells; c++) {
    cellOffsets[c + 1] = cellOffsets[c] + cellCounts[c];
  }
  const writePtr = new Int32Array(cellOffsets.subarray(0, totalCells));
  const cellStars = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    const cid = starCell[i];
    cellStars[writePtr[cid]++] = i;
  }

  const pickRay = (ray: THREE.Ray, threshold: number, matchMask: Uint8Array | null): number => {
    const ox = ray.origin.x;
    const oy = ray.origin.y;
    const oz = ray.origin.z;
    const dx = ray.direction.x;
    const dy = ray.direction.y;
    const dz = ray.direction.z;
    const invDx = Math.abs(dx) > 1e-12 ? 1 / dx : 1e30;
    const invDy = Math.abs(dy) > 1e-12 ? 1 / dy : 1e30;
    const invDz = Math.abs(dz) > 1e-12 ? 1 / dz : 1e30;

    const threshSq = threshold * threshold;
    const coarseX = cellX * SX;
    const coarseY = cellY * SY;
    const coarseZ = cellZ * SZ;

    let bestIdx = -1;
    let bestScore = Infinity;

    for (let by = 0; by < CY; by++) {
      const bMinY = minY + by * coarseY - threshold;
      const bMaxY = minY + (by + 1) * coarseY + threshold;
      for (let bz = 0; bz < CZ; bz++) {
        const bMinZ = minZ + bz * coarseZ - threshold;
        const bMaxZ = minZ + (bz + 1) * coarseZ + threshold;
        for (let bx = 0; bx < CX; bx++) {
          const bid = (by * CZ + bz) * CX + bx;
          if (coarseCounts[bid] === 0) continue;

          const bMinX = minX + bx * coarseX - threshold;
          const bMaxX = minX + (bx + 1) * coarseX + threshold;
          if (!rayHitsBox(ox, oy, oz, invDx, invDy, invDz, bMinX, bMinY, bMinZ, bMaxX, bMaxY, bMaxZ)) {
            continue;
          }

          const y0 = by * SY;
          const z0 = bz * SZ;
          const x0 = bx * SX;
          for (let gy = y0; gy < y0 + SY; gy++) {
            const cMinY = minY + gy * cellY - threshold;
            const cMaxY = minY + (gy + 1) * cellY + threshold;
            for (let gz = z0; gz < z0 + SZ; gz++) {
              const cMinZ = minZ + gz * cellZ - threshold;
              const cMaxZ = minZ + (gz + 1) * cellZ + threshold;
              const rowBase = (gy * NZ + gz) * NX;
              for (let gx = x0; gx < x0 + SX; gx++) {
                const cid = rowBase + gx;
                const start = cellOffsets[cid];
                const end = cellOffsets[cid + 1];
                if (start === end) continue;

                const cMinX = minX + gx * cellX - threshold;
                const cMaxX = minX + (gx + 1) * cellX + threshold;
                if (!rayHitsBox(ox, oy, oz, invDx, invDy, invDz, cMinX, cMinY, cMinZ, cMaxX, cMaxY, cMaxZ)) {
                  continue;
                }

                for (let p = start; p < end; p++) {
                  const idx = cellStars[p];
                  const vx = positions[idx * 3] - ox;
                  const vy = positions[idx * 3 + 1] - oy;
                  const vz = positions[idx * 3 + 2] - oz;
                  const proj = vx * dx + vy * dy + vz * dz;
                  if (proj < 0) continue;

                  const perpD2 = vx * vx + vy * vy + vz * vz - proj * proj;
                  if (perpD2 > threshSq) continue;

                  const dimmed = matchMask !== null && matchMask[idx] === 0;
                  const score = (dimmed ? 100 : 0) + Math.sqrt(perpD2 > 0 ? perpD2 : 0) * 10 + proj * 0.01;
                  if (score < bestScore) {
                    bestScore = score;
                    bestIdx = idx;
                  }
                }
              }
            }
          }
        }
      }
    }

    return bestIdx;
  };

  const findNearest = (
    starId: number,
    k: number,
    topicIds: Int8Array,
    matchMask: Uint8Array | null,
    visited?: Set<number>,
  ): number[] => {
    const topicId = topicIds[starId];
    const sx = positions[starId * 3];
    const sy = positions[starId * 3 + 1];
    const sz = positions[starId * 3 + 2];
    const [gx0, gy0, gz0] = cellOf(sx, sy, sz);
    const maxR = Math.max(NX, NY, NZ);

    const unvisIdx: number[] = [];
    const unvisD2: number[] = [];
    const visIdx: number[] = [];
    const visD2: number[] = [];

    const insert = (idxs: number[], dists: number[], id: number, d2: number, cap: number) => {
      if (idxs.length >= cap && d2 >= dists[idxs.length - 1]) return;
      let pos = idxs.length;
      while (pos > 0 && d2 < dists[pos - 1]) pos--;
      idxs.splice(pos, 0, id);
      dists.splice(pos, 0, d2);
      if (idxs.length > cap) {
        idxs.pop();
        dists.pop();
      }
    };

    const runShellSearch = (restrictTopic: boolean, respectMask: boolean, minDistSq: number) => {
      unvisIdx.length = 0;
      unvisD2.length = 0;
      visIdx.length = 0;
      visD2.length = 0;

      for (let r = 0; r <= maxR; r++) {
        const yMin = Math.max(0, gy0 - r);
        const yMax = Math.min(NY - 1, gy0 + r);
        const zMin = Math.max(0, gz0 - r);
        const zMax = Math.min(NZ - 1, gz0 + r);
        const xMin = Math.max(0, gx0 - r);
        const xMax = Math.min(NX - 1, gx0 + r);

        for (let gy = yMin; gy <= yMax; gy++) {
          const dyShell = Math.abs(gy - gy0);
          for (let gz = zMin; gz <= zMax; gz++) {
            const dzShell = Math.abs(gz - gz0);
            const rowBase = (gy * NZ + gz) * NX;
            for (let gx = xMin; gx <= xMax; gx++) {
              // Visit only the perimeter shell of radius r
              if (r > 0 && dyShell < r && dzShell < r && Math.abs(gx - gx0) < r) continue;
              const cid = rowBase + gx;
              const start = cellOffsets[cid];
              const end = cellOffsets[cid + 1];
              for (let p = start; p < end; p++) {
                const i = cellStars[p];
                if (i === starId) continue;
                if (restrictTopic && topicId >= 0 && topicIds[i] !== topicId) continue;
                if (respectMask && matchMask !== null && matchMask[i] === 0) continue;
                const dx = positions[i * 3] - sx;
                const dy = positions[i * 3 + 1] - sy;
                const dz = positions[i * 3 + 2] - sz;
                const d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < minDistSq) continue;
                if (visited?.has(i)) {
                  insert(visIdx, visD2, i, d2, k);
                } else {
                  insert(unvisIdx, unvisD2, i, d2, k);
                }
              }
            }
          }
        }

        // Exact lower bound to any point outside Chebyshev shell r
        if (unvisIdx.length + visIdx.length >= k && (unvisIdx.length > 0 || !visited?.size)) {
          let bound = Infinity;
          if (gx0 - r > 0) bound = Math.min(bound, sx - (minX + (gx0 - r) * cellX));
          if (gx0 + r + 1 < NX) bound = Math.min(bound, minX + (gx0 + r + 1) * cellX - sx);
          if (gy0 - r > 0) bound = Math.min(bound, sy - (minY + (gy0 - r) * cellY));
          if (gy0 + r + 1 < NY) bound = Math.min(bound, minY + (gy0 + r + 1) * cellY - sy);
          if (gz0 - r > 0) bound = Math.min(bound, sz - (minZ + (gz0 - r) * cellZ));
          if (gz0 + r + 1 < NZ) bound = Math.min(bound, minZ + (gz0 + r + 1) * cellZ - sz);

          if (bound === Infinity) break;
          const boundD2 = bound * bound;
          const needUnvis = unvisIdx.length > 0 ? unvisD2[0] : Infinity;
          const kthD2 =
            unvisIdx.length >= k
              ? unvisD2[k - 1]
              : Math.max(
                  unvisIdx.length ? unvisD2[unvisIdx.length - 1] : 0,
                  visIdx.length ? visD2[Math.min(visIdx.length - 1, k - 1)] : 0,
                );
          if (needUnvis <= boundD2 && kthD2 <= boundD2) break;
        }
      }
    };

    // Prefer distinct neighbors >= 1.5 units away so filaments form readable star-chart spans
    runShellSearch(true, true, 2.25);
    if (unvisIdx.length + visIdx.length < k) runShellSearch(true, true, 0);
    if (unvisIdx.length + visIdx.length < k && matchMask !== null) runShellSearch(true, false, 0);
    if (unvisIdx.length + visIdx.length < k && topicId >= 0) runShellSearch(false, false, 0);

    const result: number[] = [];
    if (unvisIdx.length > 0) result.push(unvisIdx[0]);

    let u = unvisIdx.length > 0 ? 1 : 0;
    let v = 0;
    while (result.length < k && (u < unvisIdx.length || v < visIdx.length)) {
      if (v >= visIdx.length || (u < unvisIdx.length && unvisD2[u] <= visD2[v])) {
        result.push(unvisIdx[u++]);
      } else {
        result.push(visIdx[v++]);
      }
    }
    return result;
  };

  return { pickRay, findNearest };
}
