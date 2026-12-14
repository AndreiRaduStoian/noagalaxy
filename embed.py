from pathlib import Path
import re
from urllib.parse import unquote, urlparse

import numpy as np
import polars as pl
import torch

DEFAULT_MODEL = "intfloat/multilingual-e5-base"
CACHE_PATH = Path("data/embeddings.parquet")

TOKEN_RE = re.compile(r"[^\W\d_]{3,}")
EXT_RE = re.compile(r"\.[a-z0-9]{1,6}(?=/|$)", re.IGNORECASE)

# Redirect/parked/consent/bot-wall domains that occasionally pass HTTP 200 checks
JUNK_DOMAINS = frozenset(
    {
        "expireddomains.com",
        "sedo.com",
        "sedoparking.com",
        "hugedomains.com",
        "afternic.com",
        "dan.com",
        "consent.yahoo.com",
        "validate.perfdrive.com",
        "account.nrl.com",
    }
)


def url_path_tokens(url: str | None) -> str:
    if not url:
        return ""
    path = EXT_RE.sub("", unquote(urlparse(url).path))
    return " ".join(TOKEN_RE.findall(path)[:8])


def filter_junk(df: pl.DataFrame) -> pl.DataFrame:
    if "domain" not in df.columns:
        return df
    before = len(df)
    clean = df.filter(~pl.col("domain").str.to_lowercase().is_in(JUNK_DOMAINS))
    dropped = before - len(clean)
    if dropped:
        print(f"Filtered out {dropped:,} junk/redirect-wall rows")
    return clean


def build_embed_texts(df: pl.DataFrame) -> list[str]:
    has_title = "title" in df.columns
    titles = df["title"].to_list() if has_title else [None] * len(df)
    snippets = df["snippet"].to_list()
    urls = df["url"].to_list()

    texts: list[str] = []
    for title, snippet, url in zip(titles, snippets, urls):
        t = (title or "").strip()
        s = (snippet or "").strip()
        slug = url_path_tokens(url)
        parts = [p for p in (t, s) if p]
        body = ". ".join(parts) if parts else slug
        if slug and len(body) < 280:
            body = f"{body} | {slug}"
        # E5 models require the "passage: " prefix for document embeddings
        texts.append(f"passage: {body}")
    return texts


def get_embeddings(
    df: pl.DataFrame,
    model_name: str = DEFAULT_MODEL,
    cache_path: Path | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    cache_path = cache_path or CACHE_PATH
    urls = df["url"].to_list()
    cached_map: dict[str, list[float]] = {}
    other_models_df: pl.DataFrame | None = None

    if cache_path.exists():
        cache_df = pl.read_parquet(cache_path)
        same_model = cache_df.filter(pl.col("model") == model_name)
        other_models_df = cache_df.filter(pl.col("model") != model_name)
        if len(same_model):
            cached_map = dict(
                zip(same_model["url"].to_list(), same_model["embedding"].to_list())
            )

    missing_indices: list[int] = []
    missing_seen: set[str] = set()
    for i, url in enumerate(urls):
        if url not in cached_map and url not in missing_seen:
            missing_seen.add(url)
            missing_indices.append(i)

    if missing_indices:
        from sentence_transformers import SentenceTransformer

        all_texts = build_embed_texts(df)
        to_encode = [all_texts[i] for i in missing_indices]
        new_urls = [urls[i] for i in missing_indices]

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        print(
            f"Embedding {len(to_encode):,} new URLs on {device.upper()} "
            f"({len(urls) - len(to_encode):,} cached) with {model_name}..."
        )
        model_kwargs = {"torch_dtype": torch.float16} if use_cuda else {}
        model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
        model.max_seq_length = 256

        vecs = model.encode(
            to_encode,
            batch_size=batch_size if use_cuda else 64,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        for url, vec in zip(new_urls, vecs):
            cached_map[url] = vec.tolist()

        # Persist updated cache atomically
        same_df = pl.DataFrame(
            {
                "url": list(cached_map.keys()),
                "model": [model_name] * len(cached_map),
                "embedding": list(cached_map.values()),
            },
            schema={"url": pl.String, "model": pl.String, "embedding": pl.List(pl.Float32)},
        )
        full_cache = (
            pl.concat([other_models_df, same_df], how="vertical")
            if other_models_df is not None and len(other_models_df)
            else same_df
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".parquet.tmp")
        full_cache.write_parquet(tmp)
        tmp.replace(cache_path)
        print(f"Saved {len(cached_map):,} cached embeddings to {cache_path}")
    else:
        print(f"Loaded all {len(urls):,} embeddings from cache ({cache_path})")

    emb = np.asarray([cached_map[u] for u in urls], dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.where(norms > 0, norms, 1.0)


def align_languages(emb: np.ndarray, df: pl.DataFrame, min_count: int = 30) -> np.ndarray:
    """Remove per-language mean offset so EN/NL/DE/FR pages cluster by meaning, not language."""
    if "lang" not in df.columns:
        return emb
    langs = df["lang"].fill_null("").str.strip_chars().str.to_lowercase().to_numpy()
    aligned = emb.copy()
    global_mean = emb.mean(axis=0)
    for lang in np.unique(langs):
        if not lang:
            continue
        mask = langs == lang
        if int(np.sum(mask)) >= min_count:
            aligned[mask] -= emb[mask].mean(axis=0) - global_mean
    norms = np.linalg.norm(aligned, axis=1, keepdims=True)
    return aligned / np.where(norms > 0, norms, 1.0)
