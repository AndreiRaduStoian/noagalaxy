import argparse
from pathlib import Path
import polars as pl

VERIFIED_DIR = Path("data/verified")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and deduplicate verified parquet files.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    files = sorted(
        p
        for p in VERIFIED_DIR.glob("*.parquet")
        if p != args.out and not p.name.startswith("concat_verified_")
    )
    if not files:
        raise RuntimeError(f"No parquet files found in {VERIFIED_DIR}")

    combined = pl.concat([pl.read_parquet(p) for p in files], how="diagonal_relaxed")
    deduped = combined.unique(subset=["url"], keep="first", maintain_order=True)

    out_path = args.out or (VERIFIED_DIR / f"concat_verified_{len(deduped)}.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    deduped.write_parquet(out_path)
    print(
        f"Merged {len(files)} files ({len(combined):,} rows -> {len(deduped):,} unique) "
        f"to {out_path}"
    )


if __name__ == "__main__":
    main()
