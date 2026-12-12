from pathlib import Path
import polars as pl

CANDIDATES_DIR = Path("data/candidates")

def main() -> None:
    files = sorted(
        p for p in CANDIDATES_DIR.glob("*.parquet") if not p.name.startswith("concat_candidates_")
    )
    if not files:
        raise RuntimeError(f"No parquet files found in {CANDIDATES_DIR}")

    combined = pl.concat([pl.read_parquet(p) for p in files], how="diagonal_relaxed")
    deduped = combined.unique(subset=["url"], keep="first", maintain_order=True)

    out_path = CANDIDATES_DIR / f"allrows.parquet"
    deduped.write_parquet(out_path)
    print(
        f"Merged {len(files)} files ({len(combined):,} rows -> {len(deduped):,} unique) "
        f"to {out_path}"
    )


if __name__ == "__main__":
    main()
