import argparse
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlparse

import numpy as np
import polars as pl
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import Normalizer
from stopwordsiso import stopwords
import umap

TOKEN_PATTERN = r"(?u)\b[^\W\d_]{3,}\b"
TOKEN_RE = re.compile(r"[^\W\d_]{3,}")
EXT_RE = re.compile(r"\.[a-z0-9]{1,6}(?=/|$)", re.IGNORECASE)

BASE_STOP_WORDS = frozenset(
    {
        "noa",
        "http",
        "https",
        "www",
        "html",
        "php",
        "htm",
        "asp",
        "aspx",
        "index",
        "page",
        "view",
        "article",
        "post",
        "blog",
        "news",
        "archive",
        "category",
        "tag",
        "default",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_parquet", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-neighbors", type=int, default=35)
    parser.add_argument("--min-dist", type=float, default=0.15)
    parser.add_argument("--spread", type=float, default=1.5)
    parser.add_argument("--target-weight", type=float, default=0.25)
    parser.add_argument("--squash-y", type=float, default=0.55)
    return parser.parse_args()


def default_out_dir(input_path: Path) -> Path:
    stem = input_path.stem
    name = stem.replace("_curated", "_galaxy") if "_curated" in stem else f"{stem}_galaxy"
    return Path("data/galaxies") / name


def url_path_tokens(url: str | None) -> str:
    if not url:
        return ""
    path = EXT_RE.sub("", unquote(urlparse(url).path))
    return " ".join(TOKEN_RE.findall(path))


def build_stop_words() -> list[str]:
    words = BASE_STOP_WORDS | ENGLISH_STOP_WORDS | stopwords("en") | stopwords("nl")
    return sorted(w for w in words if TOKEN_RE.fullmatch(w))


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
    docs = [
        f"{snippet or ''} {url_path_tokens(url)}"
        for snippet, url in zip(df["snippet"].to_list(), df["url"].to_list())
    ]

    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        min_df=3,
        max_df=0.25,
        ngram_range=(1, 2),
        max_features=15_000,
        token_pattern=TOKEN_PATTERN,
        stop_words=build_stop_words(),
    )
    tfidf = vectorizer.fit_transform(docs)

    n_svd = min(80, tfidf.shape[1] - 1)
    X_lsa = TruncatedSVD(n_components=n_svd, random_state=42).fit_transform(tfidf)
    X_lsa = Normalizer(norm="l2", copy=False).fit_transform(X_lsa)

    topic_ids = df["topic_id"].to_numpy()
    reducer = umap.UMAP(
        n_components=3,
        metric="cosine",
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        spread=args.spread,
        target_weight=args.target_weight,
        random_state=42,
    )
    raw_coords = reducer.fit_transform(X_lsa, y=topic_ids)
    coords = normalize_coords(raw_coords, args.squash_y)

    # 1. positions.bin (little-endian float32, interleaved x, y, z)
    coords.astype("<f4", copy=False).tofile(out_dir / "positions.bin")

    # 2. stars.json
    star_cols = df.select("url", "domain", "lang", "date", "snippet", "topic_id", "topic_score")
    stars = [
        {
            "id": i,
            "url": row["url"],
            "domain": row["domain"],
            "lang": row["lang"],
            "date": row["date"],
            "snippet": row["snippet"],
            "topic_id": int(row["topic_id"]),
            "topic_score": round(float(row["topic_score"]), 4),
        }
        for i, row in enumerate(star_cols.iter_rows(named=True))
    ]
    (out_dir / "stars.json").write_text(
        json.dumps(stars, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # 3. clusters.json
    topic_terms_col = df["topic_terms"].to_list()
    clusters = []
    for tid in sorted(int(t) for t in np.unique(topic_ids) if t >= 0):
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
            }
        )
    (out_dir / "clusters.json").write_text(
        json.dumps(clusters, ensure_ascii=False, indent=2),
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
    print(f"Stars: {len(coords):,} (unassigned: {unassigned:,}) -> {out_dir}")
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
