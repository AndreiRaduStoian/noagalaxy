import argparse
import asyncio
import html
from pathlib import Path
import re
from urllib.parse import urlparse

import aiohttp
import polars as pl

CANDIDATES_DIR = Path("data/candidates")
VERIFIED_DIR = Path("data/verified")

CONCURRENCY = 100
MAX_BYTES = 32_768
CHECKPOINT_EVERY = 1_000
TIMEOUT = aiohttp.ClientTimeout(total=8, sock_connect=5, sock_read=5)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

SCHEMA = ["url", "domain", "title", "snippet", "lang", "date"]
TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
BAD_TITLE_RE = re.compile(
    r"(?:"
    r"just a moment|attention required|checking your browser|verifying your browser|ddos-guard|"
    r"access denied|403 forbidden|^forbidden$|401 unauthorized|^unauthorized$|"
    r"\b404\b|page not found|file not found|^not found$|(?<!\w)not found$|"
    r"\b502\b|\b503\b|bad gateway|service unavailable|temporarily unavailable|"
    r"domain for sale|buy this domain|this domain (?:is|may be|has)|"
    r"domain is parked|parked domain|sedoparking|hugedomains|afternic|dan\.com|godaddy|"
    r"domain expired|account suspended|site suspended|website expired|"
    r"under construction|coming soon|"
    r"are you a robot|robot or human|verify you are human|human verification|bot verification|"
    r"security check|pardon our interruption|^please wait|please wait\.\.\.|enable javascript"
    r")",
    re.IGNORECASE,
)


def extract_title(raw: bytes, charset: str | None) -> str | None:
    try:
        text = raw.decode(charset or "utf-8", errors="replace")
    except LookupError:
        text = raw.decode("utf-8", errors="replace")
    m = TITLE_RE.search(text)
    if not m:
        return None
    title = " ".join(html.unescape(m.group(1)).split())
    if not title or BAD_TITLE_RE.search(title):
        return None
    return title


def save_parquet(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(tmp)
    tmp.replace(path)


async def check_row(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    row: dict[str, str],
) -> dict[str, str] | None:
    async with sem:
        try:
            async with session.get(row["url"], allow_redirects=True, max_redirects=5) as resp:
                if resp.status != 200:
                    resp.close()
                    return None
                if "text/html" not in resp.headers.get("content-type", "").lower():
                    resp.close()
                    return None

                chunks: list[bytes] = []
                size = 0
                async for chunk in resp.content.iter_chunked(8192):
                    chunks.append(chunk)
                    size += len(chunk)
                    if size >= MAX_BYTES:
                        break
                resp.close()

                title = extract_title(b"".join(chunks), resp.charset)
                if not title:
                    return None

                final_url = str(resp.url).split("#", 1)[0]
                domain = urlparse(final_url).netloc.lower().removeprefix("www.")
                return {
                    "url": final_url,
                    "domain": domain or row["domain"],
                    "title": title,
                    "snippet": row["snippet"],
                    "lang": row["lang"],
                    "date": row["date"],
                }
        except (aiohttp.ClientError, asyncio.TimeoutError, UnicodeError, ValueError):
            return None


async def verify_all(
    rows: list[dict[str, str]],
    out_path: Path,
    concurrency: int = CONCURRENCY,
) -> list[dict[str, str]]:
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency, limit_per_host=4, ttl_dns_cache=300)
    live: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    total = len(rows)

    async with aiohttp.ClientSession(headers=HEADERS, timeout=TIMEOUT, connector=connector) as session:
        tasks = [asyncio.create_task(check_row(session, sem, row)) for row in rows]
        for done, fut in enumerate(asyncio.as_completed(tasks), 1):
            res = await fut
            if res and res["url"] not in seen_urls:
                seen_urls.add(res["url"])
                live.append(res)

            if done % 25 == 0 or done == total:
                pct = (len(live) / done) * 100
                print(f"\rChecked {done:,}/{total:,} | live: {len(live):,} ({pct:.1f}%)", end="", flush=True)

            if done % CHECKPOINT_EVERY == 0:
                save_parquet(live, out_path)

    print()
    return live


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify candidate URLs are live HTML pages.")
    parser.add_argument(
        "input_parquet",
        nargs="?",
        type=Path,
        default=None,
        help="Candidate parquet file (default: next unverified file in data/candidates/)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output parquet path")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    return parser.parse_args()


def resolve_paths(input_arg: Path | None, out_arg: Path | None) -> tuple[Path, Path] | None:
    if input_arg is not None:
        in_path = input_arg
        stem = in_path.stem.removesuffix("_candidates")
        out_path = out_arg or (VERIFIED_DIR / f"{stem}_verified.parquet")
        return in_path, out_path

    verified_stems = {
        p.stem.removesuffix("_verified") for p in VERIFIED_DIR.glob("*.parquet")
    }
    for cand in sorted(CANDIDATES_DIR.glob("*.parquet")):
        stem = cand.stem.removesuffix("_candidates")
        if stem not in verified_stems:
            out_path = out_arg or (VERIFIED_DIR / f"{stem}_verified.parquet")
            return cand, out_path
    return None


def main() -> None:
    args = parse_args()
    resolved = resolve_paths(args.input_parquet, args.out)
    if resolved is None:
        print("No unverified candidate files found in data/candidates/.")
        return

    in_path, out_path = resolved
    rows = pl.read_parquet(in_path).to_dicts()
    if not rows:
        raise RuntimeError(f"No rows found in {in_path}")

    print(f"Verifying {len(rows):,} candidates from {in_path} -> {out_path}")
    live = asyncio.run(verify_all(rows, out_path, concurrency=args.concurrency))
    save_parquet(live, out_path)
    print(f"Wrote {len(live):,} verified pages to {out_path}")


if __name__ == "__main__":
    main()
