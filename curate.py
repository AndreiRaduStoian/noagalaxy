import argparse
from pathlib import Path
import re
from urllib.parse import unquote, urlparse

import numpy as np
import polars as pl
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from stopwordsiso import stopwords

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
    parser.add_argument("--topics", type=int, default=12)
    parser.add_argument("--min-weight", type=float, default=0.01)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def url_path_tokens(url: str | None) -> str:
    if not url:
        return ""
    path = EXT_RE.sub("", unquote(urlparse(url).path))
    return " ".join(TOKEN_RE.findall(path))


def dominant_language(df: pl.DataFrame) -> str:
    langs = df["lang"].drop_nulls().str.strip_chars().str.to_lowercase()
    counts = langs.filter(langs != "").value_counts(sort=True)
    return counts[0, "lang"] if len(counts) else ""


def build_stop_words() -> list[str]:
    words = BASE_STOP_WORDS | ENGLISH_STOP_WORDS | stopwords("en") | stopwords("nl")
    return sorted(w for w in words if TOKEN_RE.fullmatch(w))


def main() -> None:
    args = parse_args()
    out_path = args.out or (Path("data/curated") / args.input_parquet.name.replace("_verified", "_curated"))

    df = pl.read_parquet(args.input_parquet)
    docs = [
        f"{snippet or ''} {url_path_tokens(url)}"
        for snippet, url in zip(df["snippet"].to_list(), df["url"].to_list())
    ]

    lang = dominant_language(df)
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
    terms = vectorizer.get_feature_names_out()

    nmf = NMF(n_components=args.topics, init="nndsvda", max_iter=400, random_state=42)
    W = nmf.fit_transform(tfidf)
    H = nmf.components_

    top5_labels = [", ".join(terms[np.argsort(H[t])[::-1][:5]]) for t in range(args.topics)]
    top8_labels = [", ".join(terms[np.argsort(H[t])[::-1][:8]]) for t in range(args.topics)]

    row_sums = W.sum(axis=1)
    row_max = W.max(axis=1)
    unassigned = (row_max < args.min_weight) | (row_sums == 0)

    best_topic = np.argmax(W, axis=1)
    topic_id = np.where(unassigned, -1, best_topic).astype(np.int32)
    safe_sums = np.where(unassigned, 1.0, row_sums)
    topic_score = np.where(unassigned, 0.0, row_max / safe_sums).astype(np.float32)
    topic_weights = np.where(unassigned[:, None], 0.0, W / safe_sums[:, None]).astype(np.float32)
    topic_terms = ["unassigned" if t == -1 else top5_labels[t] for t in topic_id]

    enriched = df.with_columns(
        pl.Series("topic_id", topic_id, dtype=pl.Int32),
        pl.Series("topic_terms", topic_terms, dtype=pl.String),
        pl.Series("topic_score", topic_score, dtype=pl.Float32),
        pl.Series("topic_weights", topic_weights.tolist(), dtype=pl.List(pl.Float32)),
    )
    enriched.write_parquet(out_path, mkdir=True)

    counts = {int(t): int(c) for t, c in zip(*np.unique(topic_id, return_counts=True))}
    print(f"{'topic_id':>8}  {'count':>6}  top_terms")
    for t in range(args.topics):
        print(f"{t:>8}  {counts.get(t, 0):>6}  {top8_labels[t]}")
    print(f"{-1:>8}  {counts.get(-1, 0):>6}  unassigned")
    print(f"\nWrote {len(enriched):,} rows (lang={lang or 'unknown'}) to {out_path}")


if __name__ == "__main__":
    main()
