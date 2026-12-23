import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import umap

from embed import DEFAULT_MODEL, align_languages, get_embeddings


DEFAULT_CHUNK_SIZE = 25_000
MAX_TITLE_LEN = 120


def trim_title(raw: str | None, max_len: int = MAX_TITLE_LEN) -> str:
    text = " ".join((raw or "").split())
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 1].rsplit(" ", 1)[0]
    return f"{cut or text[: max_len - 1]}…"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_parquet", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--target-weight", type=float, default=0.25)
    parser.add_argument("--squash-y", type=float, default=0.55)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--seed", type=int, default=None, help="Optional UMAP random seed (single-threaded)")
    return parser.parse_args()


def write_star_meta(out_dir: Path, topic_ids: np.ndarray, topic_scores: np.ndarray) -> None:
    """Write compact 2-byte/star binary [topic_id: int8, score_u8: uint8] for instant 3D boot."""
    meta = np.empty((len(topic_ids), 2), dtype=np.uint8)
    meta[:, 0] = np.clip(topic_ids, -128, 127).astype(np.int8).view(np.uint8)
    meta[:, 1] = np.rint(np.clip(topic_scores, 0.0, 1.0) * 255.0).astype(np.uint8)
    meta.tofile(out_dir / "star_meta.bin")


def write_star_chunks(out_dir: Path, stars: list[dict], chunk_size: int) -> list[str]:
    for stale in ("stars.json", "manifest.json"):
        (out_dir / stale).unlink(missing_ok=True)
    for stale in out_dir.glob("stars_*.json"):
        stale.unlink(missing_ok=True)

    size = max(1, chunk_size)
    chunks: list[str] = []
    for idx, start in enumerate(range(0, max(1, len(stars)), size)):
        name = f"stars_{idx}.json"
        (out_dir / name).write_text(
            json.dumps(stars[start : start + size], ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        chunks.append(name)

    manifest = {
        "starCount": len(stars),
        "chunkSize": size,
        "chunks": chunks,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return chunks


def default_out_dir(input_path: Path) -> Path:
    stem = input_path.stem
    name = stem.replace("_curated", "_galaxy") if "_curated" in stem else f"{stem}_galaxy"
    return Path("data/galaxies") / name


def compute_cluster_links(
    emb: np.ndarray,
    topic_ids: np.ndarray,
    tids: list[int],
    extra_min_sim: float = 0.25,
) -> dict[int, list[dict]]:
    """Build a sparse high-D semantic bridge graph (MaxST + strong cross-links)."""
    k = len(tids)
    links: dict[int, list[dict]] = {t: [] for t in tids}
    if k < 2:
        return links

    centers = np.zeros((k, emb.shape[1]), dtype=np.float32)
    for i, tid in enumerate(tids):
        v = emb[topic_ids == tid].mean(axis=0)
        nrm = float(np.linalg.norm(v))
        centers[i] = v / nrm if nrm > 0 else v

    sim = centers @ centers.T
    np.fill_diagonal(sim, -2.0)

    # Prim's Maximum Spanning Tree guarantees every constellation joins its closest kin
    in_tree = {0}
    edges: set[tuple[int, int]] = set()
    while len(in_tree) < k:
        best_s, best_u, best_v = -2.0, -1, -1
        for u in in_tree:
            for v in range(k):
                if v not in in_tree and sim[u, v] > best_s:
                    best_s, best_u, best_v = float(sim[u, v]), u, v
        if best_v < 0:
            break
        in_tree.add(best_v)
        edges.add((min(best_u, best_v), max(best_u, best_v)))

    # Add extra strong semantic links above threshold
    for u in range(k):
        for v in range(u + 1, k):
            if sim[u, v] >= extra_min_sim:
                edges.add((u, v))

    for u, v in sorted(edges):
        links[tids[u]].append({"target": tids[v], "similarity": round(float(sim[u, v]), 4)})
    return links


def normalize_coords(raw: np.ndarray, squash_y: float) -> np.ndarray:
    coords = np.asarray(raw, dtype=np.float64)
    coords -= np.median(coords, axis=0)

    r = np.linalg.norm(coords, axis=1)
    r99 = np.percentile(r, 99)
    if r99 > 0:
        mask = r > r99
        if np.any(mask):
            clamped = r99 * (1.0 + np.tanh((r[mask] - r99) / r99))
            coords[mask] *= (clamped / r[mask])[:, None]

    max_abs = np.max(np.abs(coords))
    if max_abs > 0:
        coords *= 100.0 / max_abs

    coords[:, 1] *= squash_y
    return np.ascontiguousarray(coords, dtype=np.float32)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or default_out_dir(args.input_parquet)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pl.read_parquet(args.input_parquet)
    emb = align_languages(get_embeddings(df, model_name=args.model), df)
    topic_ids = df["topic_id"].to_numpy()

    print(f"Projecting {len(df):,} embeddings to 3D with semi-supervised UMAP...")
    reducer = umap.UMAP(
        n_components=3,
        metric="cosine",
        n_neighbors=min(35, max(5, len(df) - 1)),
        min_dist=0.25,
        spread=1.5,
        target_weight=args.target_weight,
        random_state=args.seed,
        compatibility_layout=True,
    )
    raw_coords = reducer.fit_transform(emb, y=topic_ids)
    coords = normalize_coords(raw_coords, args.squash_y)

    # 1. positions.bin (little-endian float32, interleaved x, y, z) + star_meta.bin (2 bytes/star)
    coords.astype("<f4", copy=False).tofile(out_dir / "positions.bin")
    write_star_meta(out_dir, topic_ids, df["topic_score"].to_numpy())

    # 2. Chunked stars_*.json + manifest.json (keeps every file under Cloudflare's 25 MiB limit)
    has_title = "title" in df.columns
    cols = ["url", "domain", "lang", "date", "snippet", "topic_id", "topic_score"]
    if has_title:
        cols.insert(2, "title")
    star_cols = df.select(cols)
    stars = [
        {
            "id": i,
            "url": row["url"],
            "domain": row["domain"],
            "title": trim_title(row["title"]) if has_title else "",
            "lang": row["lang"],
            "date": row["date"],
            "snippet": row["snippet"],
            "topic_id": int(row["topic_id"]),
            "topic_score": round(float(row["topic_score"]), 4),
        }
        for i, row in enumerate(star_cols.iter_rows(named=True))
    ]
    chunks = write_star_chunks(out_dir, stars, args.chunk_size)

    # 3. clusters.json (with sparse 1024-D semantic bridges)
    topic_terms_col = df["topic_terms"].to_list()
    valid_tids = sorted(int(t) for t in np.unique(topic_ids) if t >= 0)
    cluster_links = compute_cluster_links(emb, topic_ids, valid_tids)
    clusters = []
    for tid in valid_tids:
        idx = np.flatnonzero(topic_ids == tid)
        center = np.median(coords[idx], axis=0)
        clusters.append(
            {
                "topic_id": tid,
                "label": topic_terms_col[int(idx[0])],
                "count": int(len(idx)),
                "x": round(float(center[0]), 4),
                "y": round(float(center[1]), 4),
                "z": round(float(center[2]), 4),
                "links": cluster_links[tid],
            }
        )
    (out_dir / "clusters.json").write_text(
        json.dumps(clusters, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4. galaxy.parquet
    galaxy_df = df.with_columns(
        pl.Series("x", coords[:, 0], dtype=pl.Float32),
        pl.Series("y", coords[:, 1], dtype=pl.Float32),
        pl.Series("z", coords[:, 2], dtype=pl.Float32),
    )
    galaxy_df.write_parquet(out_dir / "galaxy.parquet")

    # Summary
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    spans = maxs - mins
    unassigned = int(np.sum(topic_ids < 0))
    print(
        f"Stars: {len(coords):,} ({len(chunks)} chunks, unassigned: {unassigned:,}) -> {out_dir}"
    )
    print(
        f"Bounds: X [{mins[0]:.2f}, {maxs[0]:.2f}] ({spans[0]:.2f}) | "
        f"Y [{mins[1]:.2f}, {maxs[1]:.2f}] ({spans[1]:.2f}) | "
        f"Z [{mins[2]:.2f}, {maxs[2]:.2f}] ({spans[2]:.2f})"
    )
    print(f"\n{'topic_id':>8}  {'count':>6}  {'x':>8}  {'y':>8}  {'z':>8}  label")
    for c in clusters:
        print(
            f"{c['topic_id']:>8}  {c['count']:>6}  "
            f"{c['x']:>8.2f}  {c['y']:>8.2f}  {c['z']:>8.2f}  {c['label']}"
        )


if __name__ == "__main__":
    main()
