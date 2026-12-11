from pathlib import Path
import polars as pl

VERIFIED_DIR = Path("data/verified")


def main() -> None:
    files = sorted(
        p for p in VERIFIED_DIR.glob("*.parquet") if not p.name.startswith("concat_verified_")
    )
    if not files:
        raise RuntimeError(f"No parquet files found in {VERIFIED_DIR}")

    combined = pl.concat([pl.read_parquet(p) for p in files], how="diagonal_relaxed")
    deduped = combined.unique(subset=["url"], keep="first", maintain_order=True)

    out_path = VERIFIED_DIR / f"concat_verified_{len(deduped)}.parquet"
    deduped.write_parquet(out_path)
    print(
        f"Merged {len(files)} files ({len(combined):,} rows -> {len(deduped):,} unique) "
        f"to {out_path}"
    )


if __name__ == "__main__":
    main()
