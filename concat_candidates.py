import argparse
from pathlib import Path
import polars as pl

CANDIDATES_DIR = Path("data/candidates")
SKIP_NAMES = {"allrows.parquet"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and deduplicate candidate parquet files.")
    parser.add_argument("--out", type=Path, default=CANDIDATES_DIR / "allrows.parquet")
    args = parser.parse_args()

    files = sorted(
        p
        for p in CANDIDATES_DIR.glob("*.parquet")
        if p != args.out
        and p.name not in SKIP_NAMES
        and not p.name.startswith("concat_candidates_")
    )
    if not files:
        raise RuntimeError(f"No parquet files found in {CANDIDATES_DIR}")

    combined = pl.concat([pl.read_parquet(p) for p in files], how="diagonal_relaxed")
    deduped = combined.unique(subset=["url"], keep="first", maintain_order=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    deduped.write_parquet(args.out)
    print(
        f"Merged {len(files)} files ({len(combined):,} rows -> {len(deduped):,} unique) "
        f"to {args.out}"
    )


if __name__ == "__main__":
    main()
