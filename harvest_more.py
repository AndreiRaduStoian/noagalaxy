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

MAX_PER_DOMAIN = 3
SNIPPET_LEN = 240
CHECKPOINT_EVERY = 2_500

# Untouched multilingual sources:
# - German, French, Spanish from HuggingFaceFW/fineweb-2 (train)
# - Extra Dutch from HPLT/HPLT2.0_cleaned (since fineweb-2 nld_Latn/train was exhausted)
FINEWEB2_LANGS = ["deu_Latn", "fra_Latn", "spa_Latn"]
HPLT_NL_SHARD_DIRS = ["nld_Latn_1", "nld_Latn_2", "nld_Latn_3", "nld_Latn_4", "nld_Latn_5"]
FINEWEB_DUMPS: list[str] = []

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
SELECT u AS url, text, 'nld' AS language, CAST(ts AS VARCHAR) AS date
FROM read_parquet(?)
WHERE contains(text, 'Noa') AND regexp_matches(text, '\\bNoa\\b')
"""

# (repo_id, filename, lang_bucket, schema_kind)
Shard = tuple[str, str, str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--goal",
        type=int,
        default=0,
        help="Total candidates per language to reach (0 = automatically match current English total)",
    )
    parser.add_argument(
        "--batch-limit",
        type=int,
        default=0,
        help="Optional max new candidates to write in this single run (0 = run until all languages match goal)",
    )
    parser.add_argument("--max-shards", type=int, default=0, help="0 = no limit")
    parser.add_argument("--langs", nargs="*", default=FINEWEB2_LANGS)
    parser.add_argument("--no-hplt-nl", action="store_true", help="Skip extra Dutch from HPLT 2.0")
    parser.add_argument("--dumps", nargs="*", default=FINEWEB_DUMPS)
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
    existing = list(CANDIDATES_DIR.glob("*.parquet"))
    return CANDIDATES_DIR / f"{len(existing)}_candidates.parquet"


def save_parquet(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pl.DataFrame(rows, schema=["url", "domain", "lang", "date", "snippet"]).write_parquet(tmp)
    tmp.replace(path)


def list_shards_by_lang(
    dumps: list[str],
    langs: list[str],
    include_hplt_nl: bool,
    processed: set[str],
) -> dict[str, list[Shard]]:
    fs = HfFileSystem(token=HF_TOKEN)

    def glob_repo(repo_id: str, pattern: str, lang_code: str, kind: str) -> list[Shard]:
        prefix = f"datasets/{repo_id}/"
        found = [
            (repo_id, path.removeprefix(prefix), lang_code, kind)
            for path in sorted(fs.glob(f"{prefix}{pattern}"))
        ]
        return [s for s in found if shard_key(s) not in processed]

    buckets: dict[str, list[Shard]] = {}

    for cfg in langs:
        code = norm_lang(cfg.split("_")[0])
        shards = glob_repo("HuggingFaceFW/fineweb-2", f"data/{cfg}/train/*.parquet", code, "fineweb")
        if shards:
            buckets[code] = shards

    if include_hplt_nl:
        nl_shards: list[Shard] = []
        for subdir in HPLT_NL_SHARD_DIRS:
            nl_shards.extend(glob_repo("HPLT/HPLT2.0_cleaned", f"{subdir}/*.parquet", "nld", "hplt"))
        if nl_shards:
            buckets.setdefault("nld", []).extend(nl_shards)

    if dumps:
        en_shards: list[Shard] = []
        for dump in dumps:
            en_shards.extend(glob_repo("HuggingFaceFW/fineweb", f"{dump}/*.parquet", "en", "fineweb"))
        if en_shards:
            buckets["en"] = en_shards

    return buckets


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
    goal_per_lang = args.goal if args.goal > 0 else max(existing_langs.get("en", 0), 20_000)

    print(
        f"Loaded {len(seen_urls):,} existing URLs ({len(domain_counts):,} domains) "
        f"| English baseline: {existing_langs.get('en', 0):,} -> goal {goal_per_lang:,}/lang "
        f"| skipping {len(processed):,} scanned shards"
    )

    buckets = list_shards_by_lang(args.dumps, args.langs, not args.no_hplt_nl, processed)
    active_langs = [lg for lg in buckets if existing_langs[lg] < goal_per_lang]
    if not active_langs:
        print("All configured languages have already reached the target goal!")
        return

    needed = {lg: goal_per_lang - existing_langs[lg] for lg in active_langs}
    total_needed = sum(needed.values())
    if args.batch_limit > 0:
        total_needed = min(total_needed, args.batch_limit)

    plan_str = ", ".join(
        f"{lg}:+{needed[lg]:,} ({len(buckets[lg])} shards)" for lg in active_langs
    )
    print(f"Plan [{plan_str}] -> {out_path}")

    # Track total count per language (existing + newly collected)
    total_lang_counts = Counter(existing_langs)
    cursors = {lg: 0 for lg in active_langs}
    rr_pos = 0

    def pop_next_shard() -> Shard | None:
        nonlocal rr_pos
        for _ in range(len(active_langs)):
            lg = active_langs[rr_pos % len(active_langs)]
            rr_pos += 1
            if total_lang_counts[lg] >= goal_per_lang:
                continue
            idx = cursors[lg]
            if idx < len(buckets[lg]):
                cursors[lg] = idx + 1
                return buckets[lg][idx]
        return None

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false;")

    rows: list[dict[str, str]] = []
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
            local_path = pending.result()
            shards_done += 1
            next_shard = (
                pop_next_shard()
                if (args.max_shards <= 0 or shards_done < args.max_shards)
                else None
            )
            next_pending = start_download(next_shard, tmp_dir) if next_shard is not None else None

            _, filename, lang_bucket, kind = current
            query = HPLT_QUERY if kind == "hplt" else FINEWEB_QUERY
            hit_lang_goal = False
            hit_batch_limit = False

            try:
                cur = con.execute(query, [str(local_path)])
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
                        rows.append(
                            {
                                "url": url,
                                "domain": domain,
                                "lang": str(lang or lang_bucket),
                                "date": str(date or ""),
                                "snippet": snippet,
                            }
                        )
                        if total_lang_counts[lang_bucket] >= goal_per_lang:
                            hit_lang_goal = True
                            break
                        if args.batch_limit > 0 and len(rows) >= args.batch_limit:
                            hit_batch_limit = True
                            break
                    if hit_lang_goal or hit_batch_limit:
                        break
            finally:
                local_path.unlink(missing_ok=True)

            if not hit_lang_goal and not hit_batch_limit:
                record_processed_shard(current)

            if len(rows) - last_checkpoint >= CHECKPOINT_EVERY:
                save_parquet(rows, out_path)
                last_checkpoint = len(rows)

            prog = " ".join(
                f"{lg}:{total_lang_counts[lg]:,}/{goal_per_lang:,}" for lg in active_langs
            )
            print(
                f"Shards: {shards_done} | +{len(rows):,}/{total_needed:,} [{prog}] | {filename}",
                flush=True,
            )

            if hit_batch_limit or all(total_lang_counts[lg] >= goal_per_lang for lg in active_langs):
                break

            while next_shard is not None and total_lang_counts[next_shard[2]] >= goal_per_lang:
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

    if not rows:
        print("No new candidates collected.")
        return

    save_parquet(rows, out_path)
    print(f"Wrote {len(rows):,} new candidates to {out_path}")


if __name__ == "__main__":
    main()
