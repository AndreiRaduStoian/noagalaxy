import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
import polars as pl
from sklearn.cluster import kmeans_plusplus
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from stopwordsiso import stopwords

from embed import DEFAULT_MODEL, align_languages, filter_junk, get_embeddings, url_path_tokens

TOKEN_PATTERN = r"(?u)\b[^\W\d_]{3,}\b"
TOKEN_RE = re.compile(r"[^\W\d_]{3,}")

STOP_LANGS = ("en", "nl", "de", "fr", "es", "it", "pt")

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
        "com",
        "org",
        "net",
        "index",
        "page",
        "view",
        "article",
        "post",
        "blog",
        "news",
        "nieuws",
        "archive",
        "category",
        "tag",
        "default",
        "wikipedia",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_parquet", type=Path)
    parser.add_argument("--topics", type=int, default=24)
    parser.add_argument("--stardust", type=float, default=0.15, help="Fraction of lowest-confidence stars marked -1")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def build_stop_words() -> list[str]:
    words = set(BASE_STOP_WORDS) | set(ENGLISH_STOP_WORDS)
    for lang in STOP_LANGS:
        words |= stopwords(lang)
    return sorted(w for w in words if TOKEN_RE.fullmatch(w))


def spherical_kmeans(
    emb: np.ndarray,
    k: int,
    stardust_frac: float,
    max_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(emb)
    k = min(k, n)
    centers, _ = kmeans_plusplus(emb, n_clusters=k, random_state=42)
    centers = centers.astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        sims = emb @ centers.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        new_centers = np.zeros_like(centers)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                v = emb[mask].sum(axis=0)
                nrm = float(np.linalg.norm(v))
                new_centers[c] = v / nrm if nrm > 0 else centers[c]
            else:
                new_centers[c] = centers[c]
        shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers
        if shift < 1e-4:
            break

    if 0.0 < stardust_frac < 1.0:
        best_sims = np.sum(emb * centers[labels], axis=1)
        cutoff = float(np.quantile(best_sims, stardust_frac))
        labels[best_sims < cutoff] = -1

    # Compact cluster IDs 0..K-1 sorted by size descending and align centroids
    active_counts = Counter(int(t) for t in labels if t >= 0)
    ordered_old = [old for old, _ in active_counts.most_common()]
    remap = {old: new for new, old in enumerate(ordered_old)}

    out = np.full(n, -1, dtype=np.int32)
    for old, new in remap.items():
        out[labels == old] = new

    ordered_centers = np.empty((len(ordered_old), emb.shape[1]), dtype=np.float32)
    for new, old in enumerate(ordered_old):
        v = emb[out == new].mean(axis=0)
        nrm = float(np.linalg.norm(v))
        ordered_centers[new] = v / nrm if nrm > 0 else centers[old]
    return out, ordered_centers


def ctfidf_labels(df: pl.DataFrame, topic_ids: np.ndarray, k: int) -> tuple[list[str], list[str]]:
    has_title = "title" in df.columns
    titles = df["title"].to_list() if has_title else [""] * len(df)
    snippets = df["snippet"].to_list()
    urls = df["url"].to_list()

    buckets: list[list[str]] = [[] for _ in range(k)]
    for tid, title, snippet, url in zip(topic_ids, titles, snippets, urls):
        if tid < 0:
            continue
        buckets[int(tid)].append(f"{title or ''} {snippet or ''} {url_path_tokens(url)}")
    class_docs = [" ".join(b) for b in buckets]

    vec = CountVectorizer(
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=1,
        max_features=30_000,
        stop_words=build_stop_words(),
    )
    tf = vec.fit_transform(class_docs).toarray().astype(np.float64)
    terms = vec.get_feature_names_out()

    # BERTopic class-based TF-IDF: tf_tc * log(1 + avg_words_per_class / tf_t)
    tf_sum = tf.sum(axis=0)
    avg_len = max(float(tf.sum(axis=1).mean()), 1.0)
    idf = np.log1p(avg_len / np.maximum(tf_sum, 1.0))
    scores = tf * idf

    top5: list[str] = []
    top8: list[str] = []
    for t in range(k):
        order = np.argsort(scores[t])[::-1]
        picked: list[str] = []
        for idx in order:
            term = terms[idx]
            if any(term in p or p in term for p in picked):
                continue
            picked.append(term)
            if len(picked) == 8:
                break
        top5.append(", ".join(picked[:5]) if picked else f"topic {t}")
        top8.append(", ".join(picked[:8]) if picked else f"topic {t}")
    return top5, top8


def main() -> None:
    args = parse_args()
    out_path = args.out or (
        Path("data/curated") / args.input_parquet.name.replace("_verified", "_curated")
    )

    df = filter_junk(pl.read_parquet(args.input_parquet))
    emb = align_languages(get_embeddings(df, model_name=args.model), df)

    print(f"Clustering {len(df):,} aligned embeddings into {args.topics} constellations...")
    topic_ids, centroids = spherical_kmeans(emb, args.topics, args.stardust)
    k = len(centroids)
    if k == 0:
        raise RuntimeError("Clustering produced zero valid topics.")

    # Softmax topic mixture weights from L2-normalized embedding cosine similarities
    sims = emb @ centroids.T
    logits = (sims - sims.max(axis=1, keepdims=True)) / 0.05
    exp_l = np.exp(logits)
    probs = (exp_l / exp_l.sum(axis=1, keepdims=True)).astype(np.float32)

    unassigned = topic_ids < 0
    safe_idx = np.where(unassigned, 0, topic_ids)
    topic_score = np.where(unassigned, 0.0, probs[np.arange(len(df)), safe_idx]).astype(np.float32)
    topic_weights = np.where(unassigned[:, None], 0.0, probs).astype(np.float32)

    top5_labels, top8_labels = ctfidf_labels(df, topic_ids, k)
    topic_terms = ["unassigned" if t < 0 else top5_labels[t] for t in topic_ids]

    enriched = df.with_columns(
        pl.Series("topic_id", topic_ids, dtype=pl.Int32),
        pl.Series("topic_terms", topic_terms, dtype=pl.String),
        pl.Series("topic_score", topic_score, dtype=pl.Float32),
        pl.Series("topic_weights", topic_weights.tolist(), dtype=pl.List(pl.Float32)),
    )
    enriched.write_parquet(out_path, mkdir=True)

    langs = df["lang"].fill_null("").to_list()
    print(f"\n{'topic_id':>8}  {'count':>6}  {'langs':<16}  top_terms")
    for t in range(k):
        idx = np.flatnonzero(topic_ids == t)
        lc = Counter(langs[int(i)] for i in idx)
        lang_str = " ".join(f"{lg}:{round(c / len(idx) * 100)}%" for lg, c in lc.most_common(2))
        print(f"{t:>8}  {len(idx):>6}  {lang_str:<16}  {top8_labels[t]}")
    n_unassigned = int(np.sum(topic_ids < 0))
    print(f"{-1:>8}  {n_unassigned:>6}  {'':<16}  unassigned")
    print(f"\nWrote {len(enriched):,} rows ({k} topics) to {out_path}")


if __name__ == "__main__":
    main()
