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

TARGET_COUNT = 20000
MAX_PER_DOMAIN = 3
SNIPPET_LEN = 240
FINEWEB_SUBSET = "sample/10BT"
FINEWEB2_LANGS: list[str] = ["nld_Latn"]

CANDIDATES_DIR = Path("data/candidates")

NOA_RE = re.compile(r"\bNoa\b")
SENT_END_RE = re.compile(r"[.!?](?:\s|$)")

SHARD_QUERY = """
SELECT url, text, language, date
FROM read_parquet(?)
WHERE contains(text, 'Noa') AND regexp_matches(text, '\\bNoa\\b')
"""


def next_out_path() -> Path:
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    nums = [
        int(p.name.split("_", 1)[0])
        for p in CANDIDATES_DIR.glob("*_candidates.parquet")
        if p.name.split("_", 1)[0].isdigit()
    ]
    next_id = max(nums) + 1 if nums else len(list(CANDIDATES_DIR.glob("*.parquet")))
    return CANDIDATES_DIR / f"{next_id}_candidates.parquet"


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


def list_shards() -> list[tuple[str, str]]:
    fs = HfFileSystem(token=HF_TOKEN)

    def glob_repo(repo_id: str, pattern: str) -> list[tuple[str, str]]:
        prefix = f"datasets/{repo_id}/"
        return [
            (repo_id, path.removeprefix(prefix))
            for path in sorted(fs.glob(f"{prefix}{pattern}"))
        ]

    sources = [
        glob_repo("HuggingFaceFW/fineweb", f"{FINEWEB_SUBSET}/*.parquet"),
        *(
            glob_repo("HuggingFaceFW/fineweb-2", f"data/{cfg}/train/*.parquet")
            for cfg in FINEWEB2_LANGS
        ),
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
    shards = list_shards()
    if not shards:
        raise RuntimeError("No Parquet shards found.")

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false;")

    rows: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    domain_counts: Counter[str] = Counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="noa_shards_"))

    try:
        pending = start_download(shards[0], tmp_dir)

        for i in range(len(shards)):
            local_path = pending.result()
            next_pending = start_download(shards[i + 1], tmp_dir) if i + 1 < len(shards) else None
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
                        if len(rows) >= TARGET_COUNT:
                            break
                    if len(rows) >= TARGET_COUNT:
                        break
            finally:
                local_path.unlink(missing_ok=True)

            print(
                f"Shards: {i + 1}/{len(shards)} | collected: {len(rows):,}/{TARGET_COUNT:,} "
                f"| domains: {len(domain_counts):,}",
                flush=True,
            )
            if len(rows) >= TARGET_COUNT:
                break
            assert next_pending is not None
            pending = next_pending
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    out_path = next_out_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=["url", "domain", "lang", "date", "snippet"]).write_parquet(out_path)
    print(f"Wrote {len(rows):,} candidates to {out_path}")


if __name__ == "__main__":
    main()
