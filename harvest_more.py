import argparse
from collections import Counter
from concurrent.futures import Future
from itertools import zip_longest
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

TARGET_COUNT = 20_000
MAX_PER_DOMAIN = 3
SNIPPET_LEN = 240

# Untouched 2025 FineWeb dumps (zero overlap with sample/10BT, much lower link rot)
FINEWEB_DUMPS = [
    "data/CC-MAIN-2025-26",
    "data/CC-MAIN-2025-21",
    "data/CC-MAIN-2025-18",
    "data/CC-MAIN-2025-13",
    "data/CC-MAIN-2025-08",
    "data/CC-MAIN-2025-05",
]
# Optional untouched FineWeb-2 configs (nld_Latn/train already exhausted by harvest.py)
# e.g. ["fra_Latn", "deu_Latn", "spa_Latn"]
FINEWEB2_LANGS: list[str] = []

CANDIDATES_DIR = Path("data/candidates")
STATE_PATH = CANDIDATES_DIR / ".processed_shards.txt"

NOA_RE = re.compile(r"\bNoa\b")
SENT_END_RE = re.compile(r"[.!?](?:\s|$)")

SHARD_QUERY = """
SELECT url, text, language, date
FROM read_parquet(?)
WHERE contains(text, 'Noa')
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=TARGET_COUNT)
    parser.add_argument("--max-shards", type=int, default=0, help="0 = no limit")
    parser.add_argument("--dumps", nargs="*", default=FINEWEB_DUMPS)
    parser.add_argument("--langs", nargs="*", default=FINEWEB2_LANGS)
    return parser.parse_args()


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


def shard_key(shard: tuple[str, str]) -> str:
    return f"{shard[0]}/{shard[1]}"


def load_processed_shards() -> set[str]:
    if not STATE_PATH.exists():
        return set()
    return {line.strip() for line in STATE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()}


def record_processed_shard(shard: tuple[str, str]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with STATE_PATH.open("a", encoding="utf-8") as f:
        f.write(f"{shard_key(shard)}\n")


def load_existing_candidates() -> tuple[set[str], Counter[str]]:
    seen_urls: set[str] = set()
    domain_counts: Counter[str] = Counter()
    if not CANDIDATES_DIR.exists():
        return seen_urls, domain_counts

    for path in sorted(CANDIDATES_DIR.glob("*.parquet")):
        df = pl.read_parquet(path, columns=["url", "domain"])
        for url, domain in df.iter_rows():
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            if domain:
                domain_counts[domain] += 1
    return seen_urls, domain_counts


def next_out_path() -> Path:
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(CANDIDATES_DIR.glob("*.parquet"))
    return CANDIDATES_DIR / f"{len(existing)}_candidates.parquet"


def list_shards(
    dumps: list[str],
    langs: list[str],
    processed: set[str],
) -> list[tuple[str, str]]:
    fs = HfFileSystem(token=HF_TOKEN)

    def glob_repo(repo_id: str, pattern: str) -> list[tuple[str, str]]:
        prefix = f"datasets/{repo_id}/"
        found = [
            (repo_id, path.removeprefix(prefix))
            for path in sorted(fs.glob(f"{prefix}{pattern}"))
        ]
        return [s for s in found if shard_key(s) not in processed]

    sources = [
        *(glob_repo("HuggingFaceFW/fineweb", f"{dump}/*.parquet") for dump in dumps),
        *(glob_repo("HuggingFaceFW/fineweb-2", f"data/{cfg}/train/*.parquet") for cfg in langs),
    ]
    return [shard for group in zip_longest(*sources) for shard in group if shard is not None]


def start_download(shard: tuple[str, str], tmp_dir: Path) -> Future[Path]:
    fut: Future[Path] = Future()

    def _run() -> None:
        try:
            repo_id, filename = shard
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

    seen_urls, domain_counts = load_existing_candidates()
    processed = load_processed_shards()
    print(
        f"Loaded {len(seen_urls):,} existing URLs ({len(domain_counts):,} domains) "
        f"| skipping {len(processed):,} previously scanned shards"
    )

    shards = list_shards(args.dumps, args.langs, processed)
    if args.max_shards > 0:
        shards = shards[: args.max_shards]
    if not shards:
        raise RuntimeError("No unprocessed Parquet shards left for the configured dumps/langs.")

    print(f"Found {len(shards):,} fresh shards -> will save to {out_path}")

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false;")

    rows: list[dict[str, str]] = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="noa_shards_"))

    try:
        pending = start_download(shards[0], tmp_dir)

        for i, shard in enumerate(shards):
            local_path = pending.result()
            next_pending = start_download(shards[i + 1], tmp_dir) if i + 1 < len(shards) else None
            hit_target = False
            try:
                cur = con.execute(SHARD_QUERY, [str(local_path)])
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
                        rows.append(
                            {
                                "url": url,
                                "domain": domain,
                                "lang": str(lang or ""),
                                "date": str(date or ""),
                                "snippet": snippet,
                            }
                        )
                        if len(rows) >= args.target:
                            hit_target = True
                            break
                    if hit_target:
                        break
            finally:
                local_path.unlink(missing_ok=True)

            if not hit_target:
                record_processed_shard(shard)

            print(
                f"Shards: {i + 1}/{len(shards)} | new: {len(rows):,}/{args.target:,} "
                f"| total domains: {len(domain_counts):,} | {shard[1]}",
                flush=True,
            )
            if hit_target or next_pending is None:
                break
            pending = next_pending
    except KeyboardInterrupt:
        print("\nInterrupted — saving candidates collected so far...")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not rows:
        print("No new candidates collected.")
        return

    pl.DataFrame(rows, schema=["url", "domain", "lang", "date", "snippet"]).write_parquet(out_path)
    print(f"Wrote {len(rows):,} new candidates to {out_path}")


if __name__ == "__main__":
    main()
