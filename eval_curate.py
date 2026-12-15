import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import polars as pl
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score
import umap

from curate import SEED_ANCHORS, ctfidf_labels, seeded_e5_cluster
from embed import DEFAULT_MODEL, align_languages, filter_junk, get_embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Empirically benchmark and audit Noa topic clustering strategies.")
    parser.add_argument("input_parquet", type=Path, help="Verified or curated parquet file")
    parser.add_argument(
        "--only",
        choices=("all", "A", "A32", "B", "C", "file"),
        default="all",
        help="Which strategy to run (default: all = A + A32 + B + C)",
    )
    parser.add_argument("--topics", type=int, default=24)
    parser.add_argument("--stardust", type=float, default=0.45, help="Target stardust fraction for Strategy A")
    parser.add_argument("--min-cos", type=float, default=0.27, help="Min cosine similarity for Strategy B")
    parser.add_argument("--min-margin", type=float, default=0.04, help="Min top1-top2 margin for Strategy B")
    parser.add_argument("--high-cos", type=float, default=0.35, help="High-confidence cosine escape for Strategy B")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--samples", type=int, default=0, help="Print N random + 1 borderline star per cluster")
    parser.add_argument("--audit", type=int, default=None, help="Deep-audit a single topic_id (prints 12 random stars)")
    parser.add_argument("--min-cluster-size", type=int, default=250, help="HDBSCAN min_cluster_size for Strategy C")
    return parser.parse_args()


def rank_pct(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, len(values), dtype=np.float32)
    return ranks


def apply_margin_stardust(
    emb: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
    stardust_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sims = emb @ centers.T
    top1 = sims[np.arange(len(emb)), labels]
    part = np.partition(sims, -2, axis=1)
    margin = part[:, -1] - part[:, -2]

    out = labels.copy()
    if 0.0 < stardust_frac < 1.0:
        # Require BOTH decent centroid similarity AND clear separation from runner-up
        conf = np.minimum(rank_pct(top1), rank_pct(margin))
        cutoff = float(np.quantile(conf, stardust_frac))
        out[conf < cutoff] = -1
    return out, top1, margin


def compact_clusters(emb: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = Counter(int(t) for t in labels if t >= 0)
    ordered = [old for old, _ in counts.most_common()]
    remap = {old: new for new, old in enumerate(ordered)}
    out = np.full(len(labels), -1, dtype=np.int32)
    for old, new in remap.items():
        out[labels == old] = new

    centers = np.empty((len(ordered), emb.shape[1]), dtype=np.float32)
    for new in range(len(ordered)):
        v = emb[out == new].mean(axis=0)
        nrm = float(np.linalg.norm(v))
        centers[new] = v / nrm if nrm > 0 else v
    return out, centers


def run_strategy_a(
    emb: np.ndarray,
    k: int,
    stardust_frac: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Fit full K-Means with no internal cutoff, then apply margin-aware stardust
    n = len(emb)
    rng = np.random.default_rng(seed)
    from sklearn.cluster import kmeans_plusplus

    centers, _ = kmeans_plusplus(emb, n_clusters=min(k, n), random_state=int(rng.integers(0, 1_000_000)))
    centers = centers.astype(np.float32)
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(50):
        sims = emb @ centers.T
        labels = np.argmax(sims, axis=1).astype(np.int32)
        new_centers = np.zeros_like(centers)
        for c in range(len(centers)):
            mask = labels == c
            if np.any(mask):
                v = emb[mask].sum(axis=0)
                nrm = float(np.linalg.norm(v))
                new_centers[c] = v / nrm if nrm > 0 else centers[c]
            else:
                new_centers[c] = centers[c]
        if float(np.max(np.linalg.norm(new_centers - centers, axis=1))) < 1e-4:
            centers = new_centers
            break
        centers = new_centers

    labels, top1, margin = apply_margin_stardust(emb, centers, labels, stardust_frac)
    labels, centers = compact_clusters(emb, labels)
    # Recompute exact top1/margin against final ordered centroids
    sims = emb @ centers.T
    part = np.partition(sims, -2, axis=1)
    top1 = part[:, -1]
    margin = part[:, -1] - part[:, -2]
    return labels, centers, top1, margin


def run_strategy_b(
    emb: np.ndarray,
    model_name: str,
    min_cos: float,
    min_margin: float,
    high_cos: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    labels, centers, _, top1, margin, names = seeded_e5_cluster(
        emb,
        model_name=model_name,
        anchors=SEED_ANCHORS,
        min_cos=min_cos,
        min_margin=min_margin,
        high_cos=high_cos,
    )
    return labels, centers, top1, margin, names


def run_strategy_c(
    emb: np.ndarray,
    min_cluster_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    reducer = umap.UMAP(
        n_components=10,
        n_neighbors=25,
        min_dist=0.0,
        metric="cosine",
        n_jobs=-1,
        compatibility_layout=True,
    )
    emb_10d = reducer.fit_transform(emb)
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=max(20, min_cluster_size // 10),
        cluster_selection_method="eom",
        copy=False,
        n_jobs=-1,
    )
    raw_labels = clusterer.fit_predict(emb_10d).astype(np.int32)
    labels, centers = compact_clusters(emb, raw_labels)
    if len(centers) >= 2:
        sims = emb @ centers.T
        part = np.partition(sims, -2, axis=1)
        top1 = np.where(labels >= 0, sims[np.arange(len(emb)), np.maximum(labels, 0)], part[:, -1])
        margin = part[:, -1] - part[:, -2]
    else:
        top1 = np.zeros(len(emb), dtype=np.float32)
        margin = np.zeros(len(emb), dtype=np.float32)
    return labels, centers, top1, margin


def compute_scorecard(
    name: str,
    emb: np.ndarray,
    df: pl.DataFrame,
    labels: np.ndarray,
    centers: np.ndarray,
    top1: np.ndarray,
    margin: np.ndarray,
    sample_idx: np.ndarray,
    stability_ari: float | None = None,
    elapsed_s: float = 0.0,
) -> dict:
    assigned = labels >= 0
    k = len(centers)
    sub_idx = sample_idx[labels[sample_idx] >= 0]
    sil = (
        float(silhouette_score(emb[sub_idx], labels[sub_idx], metric="cosine"))
        if k >= 2 and len(np.unique(labels[sub_idx])) >= 2
        else float("nan")
    )

    if k >= 2:
        csim = centers @ centers.T
        np.fill_diagonal(csim, -1.0)
        nn_cent = float(csim.max(axis=1).mean())
        max_cent = float(csim.max())
    else:
        nn_cent = max_cent = float("nan")

    langs = df["lang"].fill_null("").to_numpy()
    top_lang_shares = []
    sizes = []
    for t in range(k):
        m = labels == t
        cnt = int(m.sum())
        if cnt == 0:
            continue
        sizes.append(cnt)
        _, lc = np.unique(langs[m], return_counts=True)
        top_lang_shares.append(float(lc.max() / cnt))

    return {
        "name": name,
        "k": k,
        "stardust_pct": float((~assigned).mean() * 100.0),
        "sil": sil,
        "nn_cent": nn_cent,
        "max_cent": max_cent,
        "mean_cos": float(top1[assigned].mean()) if np.any(assigned) else 0.0,
        "mean_margin": float(margin[assigned].mean()) if np.any(assigned) else 0.0,
        "lang_dom": float(np.mean(top_lang_shares)) if top_lang_shares else 0.0,
        "size_range": f"{min(sizes)}/{int(np.median(sizes))}/{max(sizes)}" if sizes else "0",
        "ari": stability_ari,
        "elapsed_s": elapsed_s,
    }


def print_cluster_table(
    title: str,
    df: pl.DataFrame,
    labels: np.ndarray,
    top1: np.ndarray,
    margin: np.ndarray,
    custom_names: list[str] | None = None,
    max_rows: int = 32,
) -> list[str]:
    k = int(labels.max()) + 1 if np.any(labels >= 0) else 0
    if k == 0:
        print(f"\n=== {title}: 0 clusters ===")
        return []
    _, top8 = ctfidf_labels(df, labels, k)
    langs = df["lang"].fill_null("").to_list()
    commas = (df["snippet"].fill_null("").str.count_matches(",") >= 6).to_numpy()

    print(f"\n=== {title} ({k} clusters, stardust={int((labels < 0).sum()):,}) ===")
    hdr = f"{'tid':>3} {'count':>6} {'cos':>5} {'mrg':>5} {'list%':>5} {'langs':<15} "
    hdr += f"{'anchor':<24} top_terms" if custom_names else "top_terms"
    print(hdr)

    for t in range(min(k, max_rows)):
        idx = np.flatnonzero(labels == t)
        if len(idx) == 0:
            continue
        lc = Counter(langs[int(i)] for i in idx)
        lstr = " ".join(f"{lg}:{round(c / len(idx) * 100)}%" for lg, c in lc.most_common(2))
        list_pct = float(commas[idx].mean() * 100.0)
        line = (
            f"{t:>3} {len(idx):>6} {top1[idx].mean():>5.2f} {margin[idx].mean():>5.2f} "
            f"{list_pct:>4.0f}% {lstr:<15} "
        )
        if custom_names:
            line += f"{custom_names[t]:<24} {top8[t]}"
        else:
            line += top8[t]
        print(line)
    if k > max_rows:
        print(f"  ... ({k - max_rows} smaller clusters omitted)")
    return top8


def print_sample_audit(
    df: pl.DataFrame,
    labels: np.ndarray,
    top1: np.ndarray,
    top8: list[str],
    n_samples: int,
    custom_names: list[str] | None = None,
    only_tid: int | None = None,
) -> None:
    rng = np.random.default_rng(123)
    k = len(top8)
    tids = [only_tid] if only_tid is not None else list(range(min(k, 24)))
    if only_tid == -1:
        tids = [-1]

    for t in tids:
        idx = np.flatnonzero(labels == t)
        if len(idx) == 0:
            continue
        label = (
            "STARDUST (-1)"
            if t < 0
            else (f"{custom_names[t]} | {top8[t]}" if custom_names else top8[t])
        )
        print(f"\n[T{t:02d}] n={len(idx):,} — {label}")
        picks = rng.choice(idx, size=min(n_samples, len(idx)), replace=False)
        for i in picks:
            r = df.row(int(i), named=True)
            tit = (r.get("title") or "").replace("\n", " ")[:55]
            snip = (r.get("snippet") or "").replace("\n", " ")[:95]
            print(f"   RND cos={top1[i]:.2f} [{r['lang']}] {r['domain']} | {tit} :: {snip}")
        if t >= 0 and len(idx) >= 10:
            p10_i = idx[np.argsort(top1[idx])[len(idx) // 10]]
            r = df.row(int(p10_i), named=True)
            tit = (r.get("title") or "").replace("\n", " ")[:55]
            snip = (r.get("snippet") or "").replace("\n", " ")[:95]
            print(f"   P10 cos={top1[p10_i]:.2f} [{r['lang']}] {r['domain']} | {tit} :: {snip}")


def main() -> None:
    args = parse_args()
    raw_df = pl.read_parquet(args.input_parquet)
    df = raw_df if args.only == "file" else filter_junk(raw_df)
    emb = align_languages(get_embeddings(df, model_name=args.model), df)

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(emb), size=min(12_000, len(emb)), replace=False)

    scorecards: list[dict] = []
    runs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, list[str] | None]] = []

    if args.only == "file":
        if "topic_id" not in df.columns:
            raise SystemExit("Input parquet has no topic_id column for --only file.")
        t0 = time.perf_counter()
        labels = df["topic_id"].to_numpy().astype(np.int32)
        k = int(labels.max()) + 1 if np.any(labels >= 0) else 0
        centers = np.zeros((k, emb.shape[1]), dtype=np.float32)
        names: list[str] | None = None
        if "topic_terms" in df.columns:
            terms_col = df["topic_terms"].to_list()
            names = [f"topic {t}" for t in range(k)]
        for t in range(k):
            idx = np.flatnonzero(labels == t)
            if len(idx):
                v = emb[idx].mean(axis=0)
                centers[t] = v / max(float(np.linalg.norm(v)), 1e-12)
                if names is not None:
                    names[t] = terms_col[int(idx[0])]
        sims = emb @ centers.T
        part = np.partition(sims, -2, axis=1)
        top1 = np.where(labels >= 0, sims[np.arange(len(emb)), np.maximum(labels, 0)], part[:, -1])
        margin = part[:, -1] - part[:, -2]
        sc = compute_scorecard("Saved file", emb, df, labels, centers, top1, margin, sample_idx, None, time.perf_counter() - t0)
        scorecards.append(sc)
        runs.append(("Saved file", labels, top1, margin, names))

    if args.only in ("all", "A"):
        t0 = time.perf_counter()
        labels, centers, top1, margin = run_strategy_a(emb, args.topics, args.stardust, seed=42)
        dt = time.perf_counter() - t0
        # 3-seed stability (ARI on assigned overlap)
        alt_labels, _, _, _ = run_strategy_a(emb, args.topics, args.stardust, seed=99)
        both = (labels >= 0) & (alt_labels >= 0)
        ari = float(adjusted_rand_score(labels[both], alt_labels[both])) if np.any(both) else 0.0
        sc = compute_scorecard(f"A: KMeans K={args.topics}", emb, df, labels, centers, top1, margin, sample_idx, ari, dt)
        scorecards.append(sc)
        runs.append((sc["name"], labels, top1, margin, None))

    if args.only in ("all", "A32"):
        t0 = time.perf_counter()
        labels, centers, top1, margin = run_strategy_a(emb, 32, args.stardust, seed=42)
        dt = time.perf_counter() - t0
        alt_labels, _, _, _ = run_strategy_a(emb, 32, args.stardust, seed=99)
        both = (labels >= 0) & (alt_labels >= 0)
        ari = float(adjusted_rand_score(labels[both], alt_labels[both])) if np.any(both) else 0.0
        sc = compute_scorecard("A32: KMeans K=32", emb, df, labels, centers, top1, margin, sample_idx, ari, dt)
        scorecards.append(sc)
        runs.append((sc["name"], labels, top1, margin, None))

    if args.only in ("all", "B"):
        t0 = time.perf_counter()
        labels, centers, top1, margin, names = run_strategy_b(
            emb, args.model, args.min_cos, args.min_margin, args.high_cos
        )
        dt = time.perf_counter() - t0
        sc = compute_scorecard("B: Multi-Proto E5", emb, df, labels, centers, top1, margin, sample_idx, 1.0, dt)
        scorecards.append(sc)
        runs.append((sc["name"], labels, top1, margin, names))

    if args.only in ("all", "C"):
        t0 = time.perf_counter()
        labels, centers, top1, margin = run_strategy_c(emb, args.min_cluster_size)
        dt = time.perf_counter() - t0
        sc = compute_scorecard("C: UMAP10+HDBSCAN", emb, df, labels, centers, top1, margin, sample_idx, None, dt)
        scorecards.append(sc)
        runs.append((sc["name"], labels, top1, margin, None))

    print("\n" + "=" * 108)
    print(
        f"{'Strategy':<20} {'K':>3} {'Dust%':>6} {'Sil':>7} {'NNCent':>7} {'MaxCnt':>7} "
        f"{'Cos':>6} {'Mrg':>6} {'Lang%':>6} {'ARI':>6} {'Time':>6}  Sizes (min/med/max)"
    )
    print("-" * 108)
    for s in scorecards:
        ari_str = f"{s['ari']:.3f}" if s["ari"] is not None else "   — "
        print(
            f"{s['name']:<20} {s['k']:>3} {s['stardust_pct']:>5.1f}% {s['sil']:>7.4f} "
            f"{s['nn_cent']:>7.3f} {s['max_cent']:>7.3f} {s['mean_cos']:>6.3f} {s['mean_margin']:>6.3f} "
            f"{s['lang_dom'] * 100:>5.1f}% {ari_str:>6} {s['elapsed_s']:>5.1f}s  {s['size_range']}"
        )
    print("=" * 108)

    for title, labels, top1, margin, custom_names in runs:
        top8 = print_cluster_table(title, df, labels, top1, margin, custom_names)
        if args.audit is not None:
            print_sample_audit(df, labels, top1, top8, max(12, args.samples), custom_names, only_tid=args.audit)
        elif args.samples > 0:
            print_sample_audit(df, labels, top1, top8, args.samples, custom_names)


if __name__ == "__main__":
    main()
