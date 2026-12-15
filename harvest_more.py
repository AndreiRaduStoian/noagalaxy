import argparse
from collections import Counter
from concurrent.futures import Future
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from urllib.parse import urlparse

import duckdb
from huggingface_hub import HfFileSystem, hf_hub_download
import polars as pl

HF_TOKEN = os.environ.get("HF_TOKEN")

DEFAULT_GOAL = 200_000
DEFAULT_FILE_SIZE = 50_000
MAX_PER_DOMAIN = 3
SNIPPET_LEN = 240
CHECKPOINT_EVERY = 2_500

ALL_LANGS = ["en", "deu", "fra", "spa", "nld"]

# Ordered best-quality-first sources per language (already-scanned shards are skipped automatically)
FINEWEB_EN_DUMPS = [
    "data/CC-MAIN-2024-33",
    "data/CC-MAIN-2024-26",
    "data/CC-MAIN-2024-22",
    "data/CC-MAIN-2024-18",
    "data/CC-MAIN-2024-10",
    "data/CC-MAIN-2023-50",
    "data/CC-MAIN-2023-40",
    "data/CC-MAIN-2023-23",
    "data/CC-MAIN-2023-14",
    "data/CC-MAIN-2023-06",
]

# Each entry: (repo_id, glob_pattern, schema_kind)
LANG_SOURCES: dict[str, list[tuple[str, str, str]]] = {
    "en": [
        ("HuggingFaceFW/fineweb", f"{dump}/*.parquet", "fineweb")
        for dump in FINEWEB_EN_DUMPS
    ],
    "deu": [
        ("HPLT/HPLT2.0_cleaned", "deu_Latn/*.parquet", "hplt"),
        ("HuggingFaceFW/fineweb-2", "data/deu_Latn_removed/train/*.parquet", "fineweb"),
        ("allenai/c4", "multilingual/c4-de.tfrecord-*.json.gz", "mc4"),
    ],
    "fra": [
        ("HPLT/HPLT2.0_cleaned", "fra_Latn/*.parquet", "hplt"),
        ("HuggingFaceFW/fineweb-2", "data/fra_Latn_removed/train/*.parquet", "fineweb"),
        ("allenai/c4", "multilingual/c4-fr.tfrecord-*.json.gz", "mc4"),
    ],
    "spa": [
        ("HPLT/HPLT2.0_cleaned", "spa_Latn/*.parquet", "hplt"),
        ("HuggingFaceFW/fineweb-2", "data/spa_Latn_removed/train/*.parquet", "fineweb"),
        ("allenai/c4", "multilingual/c4-es.tfrecord-*.json.gz", "mc4"),
    ],
    "nld": [
        ("HuggingFaceFW/fineweb-2", "data/nld_Latn_removed/train/*.parquet", "fineweb"),
        ("allenai/c4", "multilingual/c4-nl.tfrecord-*.json.gz", "mc4"),
    ],
}

CANDIDATES_DIR = Path("data/candidates")
STATE_PATH = CANDIDATES_DIR / ".processed_shards.txt"

LANG_ALIASES = {
    "en": "en",
    "eng": "en",
    "nl": "nld",
    "nld": "nld",
    "de": "deu",
    "deu": "deu",
    "fr": "fra",
    "fra": "fra",
    "es": "spa",
    "spa": "spa",
}

NOA_RE = re.compile(r"\bNoa\b")
SENT_END_RE = re.compile(r"[.!?](?:\s|$)")

FINEWEB_QUERY = """
SELECT url, text, language, date
FROM read_parquet(?)
WHERE contains(text, 'Noa') AND regexp_matches(text, '\\bNoa\\b')
"""

HPLT_QUERY = """
SELECT u AS url, text, ? AS language, CAST(ts AS VARCHAR) AS date
FROM read_parquet(?)
WHERE contains(text, 'Noa') AND regexp_matches(text, '\\bNoa\\b')
"""

MC4_QUERY = """
SELECT url, text, ? AS language, timestamp AS date
FROM read_ndjson(
    ?,
    columns={url: 'VARCHAR', text: 'VARCHAR', timestamp: 'VARCHAR'},
    ignore_errors=true
)
WHERE contains(text, 'Noa') AND regexp_matches(text, '\\bNoa\\b')
"""

# (repo_id, filename, lang_bucket, schema_kind)
Shard = tuple[str, str, str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--goal",
        type=int,
        default=DEFAULT_GOAL,
        help="Total unique candidates to reach per language (default: 200,000)",
    )
    parser.add_argument(
        "--langs",
        nargs="*",
        default=ALL_LANGS,
        choices=ALL_LANGS,
        help="Languages to harvest (default: en deu fra spa nld)",
    )
    parser.add_argument(
        "--file-size",
        type=int,
        default=DEFAULT_FILE_SIZE,
        help="Rotate to a new <n>_candidates.parquet file every N rows (0 = single file)",
    )
    parser.add_argument(
        "--batch-limit",
        type=int,
        default=0,
        help="Optional max new candidates to collect in this run (0 = until all languages hit --goal)",
    )
    parser.add_argument("--max-shards", type=int, default=0, help="0 = no limit")
    return parser.parse_args()


def norm_lang(raw: str | None) -> str:
    key = (raw or "").strip().lower()
    return LANG_ALIASES.get(key, key)


def extract_domain(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def extract_snippet(text: str, width: int = SNIPPET_LEN) -> str | None:
    m = NOA_RE.search(text)
    if not m:
        return None

    pad = width * 2
    raw = text[max(0, m.start() - pad) : m.end() + pad]
    clean = " ".join(raw.split())
    m = NOA_RE.search(clean)
    if not m:
        return None

    mid = (m.start() + m.end()) // 2
    start = max(0, mid - width // 2)
    end = min(len(clean), start + width)
    start = max(0, end - width)

    if start > 0:
        sent = SENT_END_RE.search(clean, start, min(start + 45, m.start()))
        if sent and sent.end() <= m.start():
            start = sent.end()
        elif clean[start - 1] != " ":
            space = clean.find(" ", start, m.start())
            if space != -1:
                start = space + 1

    if end < len(clean):
        sent_matches = list(SENT_END_RE.finditer(clean, max(m.end(), end - 55), end))
        if sent_matches:
            end = sent_matches[-1].start() + 1
        elif clean[end] != " ":
            space = clean.rfind(" ", m.end(), end)
            if space != -1:
                end = space

    return clean[start:end].strip()


def shard_key(shard: Shard) -> str:
    return f"{shard[0]}/{shard[1]}"


def load_processed_shards() -> set[str]:
    if not STATE_PATH.exists():
        return set()
    return {
        line.strip()
        for line in STATE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def record_processed_shard(shard: Shard) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with STATE_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{shard_key(shard)}\n")


def load_existing_candidates() -> tuple[set[str], Counter[str], Counter[str]]:
    seen_urls: set[str] = set()
    domain_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    if not CANDIDATES_DIR.exists():
        return seen_urls, domain_counts, lang_counts

    for path in sorted(CANDIDATES_DIR.glob("*.parquet")):
        df = pl.read_parquet(path, columns=["url", "domain", "lang"])
        for url, domain, lang in df.iter_rows():
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            if domain:
                domain_counts[domain] += 1
            lg = norm_lang(lang)
            if lg:
                lang_counts[lg] += 1
    return seen_urls, domain_counts, lang_counts


def next_out_path() -> Path:
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    nums = []
    for p in CANDIDATES_DIR.glob("*_candidates.parquet"):
        prefix = p.name.split("_", 1)[0]
        if prefix.isdigit():
            nums.append(int(prefix))
    next_id = max(nums) + 1 if nums else len(list(CANDIDATES_DIR.glob("*.parquet")))
    return CANDIDATES_DIR / f"{next_id}_candidates.parquet"


def save_parquet(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pl.DataFrame(rows, schema=["url", "domain", "lang", "date", "snippet"]).write_parquet(tmp)
    tmp.replace(path)


def list_shards_by_lang(langs: list[str], processed: set[str]) -> dict[str, list[Shard]]:
    fs = HfFileSystem(token=HF_TOKEN)
    buckets: dict[str, list[Shard]] = {}

    for lg in langs:
        shards: list[Shard] = []
        for repo_id, pattern, kind in LANG_SOURCES.get(lg, []):
            prefix = f"datasets/{repo_id}/"
            try:
                paths = sorted(fs.glob(f"{prefix}{pattern}"))
            except Exception as exc:
                print(f"[warn] could not list {repo_id}/{pattern}: {exc}", flush=True)
                continue
            for path in paths:
                shard: Shard = (repo_id, path.removeprefix(prefix), lg, kind)
                if shard_key(shard) not in processed:
                    shards.append(shard)
        if shards:
            buckets[lg] = shards

    return buckets


def query_shard(con: duckdb.DuckDBPyConnection, local_path: Path, lang_bucket: str, kind: str):
    if kind == "hplt":
        return con.execute(HPLT_QUERY, [lang_bucket, str(local_path)])
    if kind == "mc4":
        return con.execute(MC4_QUERY, [lang_bucket, str(local_path)])
    return con.execute(FINEWEB_QUERY, [str(local_path)])


def start_download(shard: Shard, tmp_dir: Path) -> Future[Path]:
    fut: Future[Path] = Future()

    def _run() -> None:
        try:
            repo_id, filename, _, _ = shard
            dest = tmp_dir / repo_id.replace("/", "__")
            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                token=HF_TOKEN,
                local_dir=dest,
            )
            fut.set_result(Path(path))
        except BaseException as exc:
            fut.set_exception(exc)

    threading.Thread(target=_run, daemon=True).start()
    return fut


def main() -> None:
    args = parse_args()
    out_path = next_out_path()

    seen_urls, domain_counts, existing_langs = load_existing_candidates()
    processed = load_processed_shards()
    goal = args.goal

    print(
        f"Loaded {len(seen_urls):,} existing URLs ({len(domain_counts):,} domains) "
        f"| goal: {goal:,}/lang | skipping {len(processed):,} scanned shards"
    )

    needed_langs = [lg for lg in args.langs if existing_langs[lg] < goal]
    if not needed_langs:
        print(f"All requested languages already have >= {goal:,} candidates!")
        return

    buckets = list_shards_by_lang(needed_langs, processed)
    active_langs = [lg for lg in needed_langs if lg in buckets]
    if not active_langs:
        raise RuntimeError("No unprocessed shards left for any requested language.")

    needed = {lg: goal - existing_langs[lg] for lg in active_langs}
    total_needed = sum(needed.values())
    if args.batch_limit > 0:
        total_needed = min(total_needed, args.batch_limit)

    plan_str = ", ".join(
        f"{lg}:+{needed[lg]:,} ({len(buckets[lg]):,} shards)" for lg in active_langs
    )
    print(f"Plan [{plan_str}] -> {out_path} (rotates every {args.file_size:,} rows)")

    total_lang_counts = Counter(existing_langs)
    cursors = {lg: 0 for lg in active_langs}
    rr_pos = 0

    def pop_next_shard() -> Shard | None:
        nonlocal rr_pos
        for _ in range(len(active_langs)):
            lg = active_langs[rr_pos % len(active_langs)]
            rr_pos += 1
            if total_lang_counts[lg] >= goal:
                continue
            idx = cursors[lg]
            if idx < len(buckets[lg]):
                cursors[lg] = idx + 1
                return buckets[lg][idx]
        return None

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false;")

    rows: list[dict[str, str]] = []
    total_collected = 0
    shards_done = 0
    last_checkpoint = 0
    tmp_dir = Path(tempfile.mkdtemp(prefix="noa_shards_"))

    try:
        current = pop_next_shard()
        if current is None:
            print("Nothing to harvest.")
            return
        pending = start_download(current, tmp_dir)

        while current is not None:
            shards_done += 1
            next_shard = (
                pop_next_shard()
                if (args.max_shards <= 0 or shards_done < args.max_shards)
                else None
            )
            next_pending = start_download(next_shard, tmp_dir) if next_shard is not None else None

            _, filename, lang_bucket, kind = current
            hit_lang_goal = False
            hit_batch_limit = False
            shard_ok = False
            local_path: Path | None = None

            try:
                local_path = pending.result()
                cur = query_shard(con, local_path, lang_bucket, kind)
                while batch := cur.fetchmany(1000):
                    for url, text, lang, date in batch:
                        if not url or not text or url in seen_urls:
                            continue
                        domain = extract_domain(url)
                        if not domain or domain_counts[domain] >= MAX_PER_DOMAIN:
                            continue
                        snippet = extract_snippet(text)
                        if not snippet:
                            continue

                        seen_urls.add(url)
                        domain_counts[domain] += 1
                        total_lang_counts[lang_bucket] += 1
                        total_collected += 1
                        rows.append(
                            {
                                "url": url,
                                "domain": domain,
                                "lang": str(lang or lang_bucket),
                                "date": str(date or ""),
                                "snippet": snippet,
                            }
                        )
                        if total_lang_counts[lang_bucket] >= goal:
                            hit_lang_goal = True
                            break
                        if args.batch_limit > 0 and total_collected >= args.batch_limit:
                            hit_batch_limit = True
                            break
                    if hit_lang_goal or hit_batch_limit:
                        break
                shard_ok = True
            except Exception as exc:
                print(f"[warn] skipping {filename}: {exc}", flush=True)
            finally:
                if local_path is not None:
                    local_path.unlink(missing_ok=True)

            if shard_ok and not hit_lang_goal and not hit_batch_limit:
                record_processed_shard(current)

            # Rotate to a new numbered candidate file every --file-size rows
            if args.file_size > 0 and len(rows) >= args.file_size:
                save_parquet(rows, out_path)
                print(f"Saved {len(rows):,} candidates to {out_path}", flush=True)
                rows.clear()
                last_checkpoint = 0
                out_path = next_out_path()
            elif len(rows) - last_checkpoint >= CHECKPOINT_EVERY:
                save_parquet(rows, out_path)
                last_checkpoint = len(rows)

            prog = " ".join(
                f"{lg}:{total_lang_counts[lg]:,}/{goal:,}" for lg in active_langs
            )
            print(
                f"Shards: {shards_done} | +{total_collected:,}/{total_needed:,} "
                f"[{prog}] | {filename}",
                flush=True,
            )

            if hit_batch_limit or all(total_lang_counts[lg] >= goal for lg in active_langs):
                break

            while next_shard is not None and total_lang_counts[next_shard[2]] >= goal:
                next_shard = (
                    pop_next_shard()
                    if (args.max_shards <= 0 or shards_done < args.max_shards)
                    else None
                )
                next_pending = start_download(next_shard, tmp_dir) if next_shard is not None else None

            if next_shard is None or next_pending is None:
                break
            current = next_shard
            pending = next_pending
    except KeyboardInterrupt:
        print("\nInterrupted — saving candidates collected so far...")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if rows:
        save_parquet(rows, out_path)
        print(f"Wrote {len(rows):,} new candidates to {out_path}")
    elif total_collected == 0:
        print("No new candidates collected.")


if __name__ == "__main__":
    main()
