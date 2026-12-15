from pathlib import Path
import re
from urllib.parse import unquote, urlparse

import numpy as np
import polars as pl
import torch

DEFAULT_MODEL = "intfloat/multilingual-e5-large"
CACHE_PATH = Path("data/embeddings.parquet")

TOKEN_RE = re.compile(r"[^\W\d_]{3,}")
EXT_RE = re.compile(r"\.[a-z0-9]{1,6}(?=/|$)", re.IGNORECASE)

# Redirect/parked/auction/consent/bot-wall domains that occasionally pass HTTP 200 checks
JUNK_DOMAINS = frozenset(
    {
        "expireddomains.com",
        "sedo.com",
        "sedoparking.com",
        "hugedomains.com",
        "afternic.com",
        "dan.com",
        "bodis.com",
        "parkingcrew.net",
        "sav.com",
        "dropcatch.com",
        "nicsell.com",
        "ts1.domainname.de",
        "consent.yahoo.com",
        "validate.perfdrive.com",
        "account.nrl.com",
        "signon.springer.com",
        "chooser.crossref.org",
        "movie-discovery.com",
    }
)

# Multilingual bot-wall, parked, private-site, hijacked-casino, and placeholder titles
JUNK_TITLE_PATTERN = (
    r"(?i)(?:"
    r"making sure you['’]re not a bot|client challenge|crowdsec challenge|"
    r"just a moment|attention required|checking your browser|verifying your browser|"
    r"human verification|bot verification|ddos-guard|access denied|"
    r"^loading\.{0,3}$|^redirecting\.{0,3}$|^submit this form$|"
    r"^domain details page$|^dropcatch\.com$|this website is for sale|"
    r"is for sale at auction|\bstopbid\b|directnic expired|expired domain|"
    r"domain for sale|buy this domain|domain is parked|parked domain|"
    r"resources and information\.?$|"
    r"domain reserved|reserved domain|deze domeinnaam is gereserveerd|"
    r"placeholder - antagonist|this site can['’]t be reached|"
    r"^private website$|^private site$|^sitio privado$|^site priv[eé]$|^priv[eé]site$|"
    r"^site en construction$|undergoing maintenance|under construction|"
    r"account suspended|site suspended|website expired|"
    r"cuenta suspendida|sitio suspendido|compte suspendu|"
    r"\b404 not found\b|\b403 forbidden\b|\b502 bad gateway\b|\b503 service\b|"
    r"\bslot\s*(?:777|88|gacor|online|resmi|terpercaya|maxwin)\b|"
    r"\b(?:gacor|togel|judol|sbobet|bandar\s*togel|situs\s*(?:slot|toto|judi|game\s+online)|"
    r"daftar\s*slot|link\s*alternatif|maxwin|rtp\s*slot|depo\s*\d+k|\bdepo\d+\b|"
    r"game\s+online\s+terpercaya|bonus\s+new\s+member|"
    r"agen\s*slot|judi\s*online|join and play top slots)\b"
    r")"
)

# Adult tube/escort domains and titles (deliberately excludes news phrases like "sex tape")
ADULT_PATTERN = (
    r"(?i)(?:"
    r"\b(?:porn|porno|xxx|xnxx|xvideos|pornhub|javhd|missav|hentai|milf|"
    r"blowjob|camgirl|escort|escorts|nude videos|free sex|cam sex|"
    r"live webcam|amateur orgy|anal sex)\b|xxxtube|porntube|sextube"
    r")"
)

# Title-case acronym false positives: Argentine NOA (Noroeste Argentino) & Dutch NOA (Afbouw)
ACRONYM_PATTERN = (
    r"(?i)(?:"
    r"\b(?:noa\s+y\s+nea|nea\s+y\s+noa|regi[oó]n\s+(?:del\s+)?noa|"
    r"noroeste\s+argentino|alto\s+noa|provincias\s+del\s+noa|cuenca\s+del\s+noa|zona\s+noa)\b|"
    r"\bnoa\b.{0,100}\b(?-i:Salta|Jujuy|Tucum[aá]n|Catamarca|Santiago del Estero)\b|"
    r"\b(?-i:Salta|Jujuy|Tucum[aá]n|Catamarca|Santiago del Estero)\b.{0,100}\bnoa\b|"
    r"\b(?:noa[-\s]afbouw|noa[-\s]garantie|noa\s+erkend|noa\s+hoofdprijs|"
    r"branchevereniging\s+noa|ondernemersvereniging\s+noa|fosag\s+en\s+noa)\b|"
    r"\bnoa\b.{0,60}\b(?:stukadoor|afbouw|afbouwbedrij)\b|"
    r"\b(?:stukadoor|afbouw|afbouwbedrij)\b.{0,60}\bnoa\b"
    r")"
)

LANG_ALIASES = {
    "eng": "en",
    "nl": "nld",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
    "pt": "por",
    "it": "ita",
}


def url_path_tokens(url: str | None) -> str:
    if not url:
        return ""
    path = EXT_RE.sub("", unquote(urlparse(url).path))
    return " ".join(TOKEN_RE.findall(path)[:8])


def normalize_lang_col(df: pl.DataFrame) -> pl.DataFrame:
    if "lang" not in df.columns:
        return df
    return df.with_columns(
        pl.col("lang")
        .fill_null("")
        .str.strip_chars()
        .str.to_lowercase()
        .replace(LANG_ALIASES)
        .alias("lang")
    )


def filter_junk(df: pl.DataFrame) -> pl.DataFrame:
    clean = normalize_lang_col(df)
    before = len(clean)

    if "domain" in clean.columns:
        clean = clean.filter(~pl.col("domain").str.to_lowercase().is_in(JUNK_DOMAINS))
    after_domain = len(clean)

    if "title" in clean.columns:
        clean = clean.filter(
            ~pl.col("title").fill_null("").str.strip_chars().str.contains(JUNK_TITLE_PATTERN)
        )
    after_title = len(clean)

    adult_cols = [pl.col(c).fill_null("") for c in ("domain", "title") if c in clean.columns]
    if adult_cols:
        clean = clean.filter(~pl.concat_str(adult_cols, separator=" ").str.contains(ADULT_PATTERN))
    after_adult = len(clean)

    text_cols = [pl.col(c).fill_null("") for c in ("title", "snippet") if c in clean.columns]
    if text_cols:
        clean = clean.filter(~pl.concat_str(text_cols, separator=" ").str.contains(ACRONYM_PATTERN))
    after_acronym = len(clean)

    dom_d = before - after_domain
    tit_d = after_domain - after_title
    adu_d = after_title - after_adult
    acr_d = after_adult - after_acronym
    total_d = before - after_acronym
    if total_d:
        print(
            f"Filtered out {total_d:,} junk rows "
            f"({dom_d:,} domains, {tit_d:,} bot/parked/casino titles, "
            f"{adu_d:,} adult, {acr_d:,} NOA acronyms)"
        )
    return clean


def uses_e5_prefix(model_name: str) -> bool:
    return "e5" in model_name.lower()


def build_embed_texts(df: pl.DataFrame, model_name: str = DEFAULT_MODEL) -> list[str]:
    has_title = "title" in df.columns
    titles = df["title"].to_list() if has_title else [None] * len(df)
    snippets = df["snippet"].to_list()
    urls = df["url"].to_list()
    prefix = "passage: " if uses_e5_prefix(model_name) else ""

    texts: list[str] = []
    for title, snippet, url in zip(titles, snippets, urls):
        t = (title or "").strip()
        s = (snippet or "").strip()
        slug = url_path_tokens(url)
        parts = [p for p in (t, s) if p]
        body = ". ".join(parts) if parts else slug
        if slug and len(body) < 280:
            body = f"{body} | {slug}"
        texts.append(f"{prefix}{body}")
    return texts


def get_embeddings(
    df: pl.DataFrame,
    model_name: str = DEFAULT_MODEL,
    cache_path: Path | None = None,
    batch_size: int | None = None,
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

        all_texts = build_embed_texts(df, model_name=model_name)
        to_encode = [all_texts[i] for i in missing_indices]
        new_urls = [urls[i] for i in missing_indices]

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        is_large = any(tag in model_name.lower() for tag in ("large", "bge-m3"))
        bs = batch_size or ((128 if is_large else 256) if use_cuda else 32)
        print(
            f"Embedding {len(to_encode):,} new URLs on {device.upper()} (batch={bs}, "
            f"{len(urls) - len(to_encode):,} cached) with {model_name}..."
        )
        model_kwargs = {"torch_dtype": torch.float16} if use_cuda else {}
        try:
            model = SentenceTransformer(
                model_name, device=device, model_kwargs=model_kwargs, local_files_only=True
            )
        except OSError:
            model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
        model.max_seq_length = 256

        vecs = model.encode(
            to_encode,
            batch_size=bs,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        del model
        if use_cuda:
            torch.cuda.empty_cache()

        new_df = pl.DataFrame(
            {
                "url": pl.Series("url", new_urls, dtype=pl.String),
                "model": pl.Series("model", [model_name] * len(new_urls), dtype=pl.String),
                "embedding": pl.Series(
                    "embedding", vecs, dtype=pl.Array(pl.Float32, vecs.shape[1])
                ).cast(pl.List(pl.Float32)),
            }
        )
        parts: list[pl.DataFrame] = []
        if other_models_df is not None and len(other_models_df):
            parts.append(other_models_df)
        if cache_path.exists() and len(same_model):
            parts.append(same_model)
        parts.append(new_df)
        full_cache = pl.concat(parts, how="vertical")

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".parquet.tmp")
        full_cache.write_parquet(tmp)
        tmp.replace(cache_path)
        for url, vec in zip(new_urls, vecs):
            cached_map[url] = vec
        print(f"Saved {len(cached_map):,} cached embeddings to {cache_path}")
    else:
        print(f"Loaded all {len(urls):,} embeddings from cache ({cache_path})")

    emb = np.asarray([cached_map[u] for u in urls], dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.where(norms > 0, norms, 1.0)


def align_languages(emb: np.ndarray, df: pl.DataFrame, min_count: int = 30) -> np.ndarray:
    """Zero-center each language on the origin to remove E5's narrow cone and language offsets."""
    global_mean = emb.mean(axis=0)
    if "lang" not in df.columns:
        aligned = emb - global_mean
    else:
        langs = normalize_lang_col(df)["lang"].to_numpy()
        aligned = emb.copy()
        for lang in np.unique(langs):
            mask = langs == lang
            if lang and int(np.sum(mask)) >= min_count:
                aligned[mask] -= emb[mask].mean(axis=0)
            else:
                aligned[mask] -= global_mean
    norms = np.linalg.norm(aligned, axis=1, keepdims=True)
    return aligned / np.where(norms > 0, norms, 1.0)
