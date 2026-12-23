# Noa

An interactive 3D star map of ~100,000 live web pages that mention the name **Noa** across English, Dutch, Spanish, French, and German. Each star is a real page grouped into 24 topic constellations, with a hidden personal note sitting at `(0, 0, 0)`.

I built the whole thing from scratch: scraping and verifying web-crawl shards in Python, clustering multilingual text with dense embeddings, laying everything out in 3D with UMAP, and writing custom Three.js/GLSL shaders so 100k stars and layered volumetric-looking clouds run smoothly at 4K.

Find it at https://mijnnoa.com

[![Noa 3D galaxy demo](demo.webp)](https://github.com/user-attachments/assets/75c40955-6ac3-484d-890f-4bb9305b8351)

## How the pipeline fits together

Everything runs offline in Python (managed with `uv`) and outputs static binary/JSON files that the Vite + Three.js frontend loads directly:

1. `harvest.py` / `harvest_more.py` stream shards from Hugging Face (FineWeb, FineWeb-2, HPLT 2.0, mC4), pull out pages matching `\bNoa\b`, and cap results at 3 URLs per domain.
2. `concat_candidates.py` merges candidate shards and drops duplicate URLs.
3. `verify.py` checks every URL live with `aiohttp`, keeps `200 OK` HTML pages with real `<title>` tags, and drops dead links, parked domains, and bot walls.
4. `concat_verified.py` merges verified batches into a single Parquet file (~103k live pages before final junk filtering).
5. `embed.py` + `curate.py` clean out remaining spam/acronym false positives, compute 1024-D multilingual embeddings, align the five languages, and assign each page to one of 24 constellations (or leave it as ambient stardust).
6. `layout_3d.py` runs semi-supervised 3D UMAP, builds a semantic bridge graph between constellations, and writes compact binary + chunked JSON files for Cloudflare Workers static hosting.
7. `web/` renders the galaxy in vanilla TypeScript + Three.js (no UI frameworks).

## Harvesting and verification

The main catch with Common Crawl datasets is link rot and rate limits.

Early on, querying Parquet directly over `hf://` with DuckDB triggered hundreds of range requests per shard and ran straight into Hugging Face `429` limits. `harvest_more.py` fixes this by downloading whole shards to a temp folder on a background thread (`hf_hub_download`) while DuckDB scans the previous shard locally, deleting each shard right after. DuckDB pre-filters with `contains(text, 'Noa') AND regexp_matches(text, '\bNoa\b')` so case-sensitive matches skip `NOA`, `Noah`, and `Genoa` before Python builds a ~240-char snippet snapped to sentence/word boundaries. Completed shard paths are logged to `data/candidates/.processed_shards.txt` so long runs can stop and resume without rescanning anything.

Because plenty of crawled URLs are dead or parked, `verify.py` runs 100 concurrent streaming `GET` requests (`5s` connect, `8s` total timeout), checks for `200 OK` and `text/html`, reads at most the first `32 KB` to parse `<title>`, and aborts the stream right away. `embed.py` does one more cleanup pass (`filter_junk`) for things that still return `200 OK`: hijacked casino/slot titles, parked domain redirects, adult domains, and title-case acronym collisions like Argentine *NOA* (Noroeste Argentino) and the Dutch *NOA* trade association.

## How `curate.py` works

Categorizing ~100k short snippets across five languages that all share the same proper noun turned out to be trickier than expected. Three things broke in early attempts:

- Raw multilingual embeddings group by language first and topic second. Spanish sports pages ended up closer to Spanish recipes than to English sports pages.
- `multilingual-e5` vectors sit inside a narrow cone in 1024-D space, so even completely unrelated pages have pairwise cosine similarity around `0.75-0.85`.
- Almost half of all pages mentioning "Noa" are random blog comments, personal bios, or one-off mentions. Forcing every single star into a topic ruins the purity of the actual constellations.

### Embeddings and language alignment (`embed.py`)

Each page is turned into `passage: <title>. <snippet> | <url path tokens>` (adding up to 8 alphabetic URL slug words when the snippet is short) and encoded with `intfloat/multilingual-e5-large` in FP16 on GPU. Embeddings are cached by `(url, model)` in `data/embeddings.parquet` so iterating on clustering or layout takes seconds instead of re-running the transformer.

To fix both the narrow-cone anisotropy and the language bias, `align_languages()` zero-centers each language on its own mean vector (for languages with at least 30 rows; otherwise the global mean) and L2-normalizes back to unit length:

```python
aligned[mask] = emb[mask] - emb[mask].mean(axis=0)
aligned /= np.linalg.norm(aligned, axis=1, keepdims=True)
```

Not adding the global mean back is the key step. It spreads vectors across the full unit sphere instead of one corner of it and lines up equivalent topics across English, Dutch, Spanish, French, and German.

### Multi-prototype seeded clustering (`curate.py`)

I wrote `eval_curate.py` to compare Spherical K-Means (`K=24` and `K=32`), UMAP-10D + HDBSCAN, and seeded E5 prototypes on silhouette score, centroid separation, margin, and seed stability. Unsupervised K-Means kept merging unrelated topics around frequent names, and HDBSCAN dumped a huge chunk of the corpus into one mega-cluster.

The final version in `curate.py` uses 24 hand-curated constellations in `SEED_ANCHORS`, split into 47 smaller sub-queries:

1. Each constellation has a `(display_name, query_topic, sub_queries)` tuple. Splitting broad categories into 2 or 3 sub-queries (for example, *Music* splits into live/classical, pop/Latin, and rock/electronic; *Style & Fragrance* splits into Cacharel perfume, Messika jewelry, and clothing) keeps distinct sub-topics from averaging into one blurry centroid. Decoupling `display_name` from `query_topic` also lets me rename labels for the UI without shifting clusters.
2. All 47 queries (`query: <topic> — <sub_query>`) are encoded and zero-centered. Document-to-query similarities `emb @ q.T` are column-standardized so broader queries do not steal unrelated pages. The top matches for each sub-query are averaged into initial passage-space prototypes (`init_proto`).
3. Two damped refinement iterations adapt those prototypes to the actual dataset. Only high-confidence matches (`top1 >= 0.25`, `margin >= 0.03`) contribute to a sub-prototype's updated centroid, blended `0.60 * empirical + 0.40 * init_proto` so prototypes stay anchored to their intended theme.
4. For final assignment, similarities across sub-prototypes are max-pooled into their 24 parent constellations. A star gets assigned if it passes either:
   - `top1 >= 0.27` and `margin >= 0.04` (clear match with separation from the second-best constellation), or
   - `top1 >= 0.35` and `margin >= 0.01` (escape hatch for genuine sibling overlap, like *Football* vs *World Sports* or *Film* vs *El Diario de Noa*).

Anything below those thresholds gets `topic_id = -1` (~45% of the dataset) and renders as dim silver-blue background stardust rather than polluting a constellation. `curate.py` also computes softmax mixture probabilities (`T = 0.08`) so star size and brightness scale with match confidence, and prints class-based TF-IDF (`ctfidf_labels`) top terms per cluster for quick sanity checks.

## How `layout_3d.py` works

`layout_3d.py` projects the aligned 1024-D embeddings into 3D coordinates and packs them into assets the browser can load quickly.

### Semi-supervised 3D UMAP

Coordinates come from `umap.UMAP(n_components=3, metric="cosine", n_neighbors=35, min_dist=0.25, spread=1.5, target_weight=0.25)` fit with `y=topic_ids`.

Setting `target_weight=0.25` keeps 75% of the layout driven by pure 1024-D cosine neighborhoods while giving the 24 constellations a gentle nudge apart. UMAP treats `-1` labels as unlabeled automatically, so ambient stardust drifts near textually related clusters instead of piling into a separate blob.

### Normalization and disc shaping

Raw UMAP coordinates have arbitrary bounds and occasionally throw a few stray points far into space, which breaks camera zoom limits. `normalize_coords()` cleans this up in three steps:

1. Center on the coordinate-wise median so the heart of the galaxy sits near `(0, 0, 0)`.
2. Soft-clamp any point beyond the 99th percentile radius `r99` along its own direction using `r99 * (1 + tanh((r - r99) / r99))`. Extreme outliers stay bounded under `2 * r99` without creating a hard spherical wall.
3. Scale uniformly into `[-100, 100]` and multiply `y` by `squash_y = 0.55` to flatten the cloud into a galactic disc.

### 1024-D semantic bridges

Instead of drawing arbitrary spiderweb lines inside every cluster, `compute_cluster_links()` computes each constellation's unit-normalized centroid in the original 1024-D space and builds a sparse graph: Prim's Maximum Spanning Tree guarantees every constellation connects to its closest semantic neighbor, plus any additional pair with cosine similarity `>= 0.25`. Those edges are saved into `clusters.json` and used in Three.js to place curved gas rivers, drifting dust streams, and asteroid debris between related constellations.

### Asset packing for fast first paint and Cloudflare limits

A single `stars.json` for 100k pages is ~45 MB uncompressed, which delays first paint and hits Cloudflare Workers' 25 MiB per-file asset cap. `layout_3d.py` writes four aligned outputs to `data/galaxies/<name>/`:

- `positions.bin` (~1.2 MB): raw interleaved little-endian `float32` `(x, y, z)` coordinates, uploaded straight into a `THREE.BufferAttribute`.
- `star_meta.bin` (~201 KB): 2 bytes per star (`int8 topic_id` + quantized `uint8 topic_score`). Combined with `positions.bin` and `clusters.json` (~5 KB), the browser only needs **~1.4 MB** to render the entire interactive 3D galaxy right away.
- `stars_0.json .. stars_k.json` + `manifest.json`: star text metadata split into 25,000-row chunks (~2-3 MB gzipped each), streamed quietly in the background after the first frame renders. If you click a star before its chunk arrives, the preview card hydrates live as soon as the chunk finishes.
- `galaxy.parquet`: full dataset with `x, y, z` appended for offline inspection.

## How cloud generation and rendering work

The atmosphere is built from four instanced cloud layers plus a pre-baked cubemap skybox (`web/src/scene.ts` and `web/src/shaders.ts`).

### Fixing zoom-in lag: pre-baked FBM atlas and vertex culling

In the first version of the clouds, every overlapping billboard ran 3 calls to 4-octave domain-warped FBM in its fragment shader (12 octaves = 48 hashes per pixel). That looked great from the overview, where each quad was small, but zooming into a cluster made 30-50 giant overlapping clouds cover the entire screen and tanked framerate even with only 20k stars.

Two changes brought zoomed-in 4K rendering back to locked framerate with virtually the same look:

- **One-shot GPU FBM atlas (`bakeCloudAtlas`):** At startup, `CLOUD_ATLAS_BAKE_FRAGMENT_SHADER` renders a `1024x1024` `WebGLRenderTarget` split into a 2x2 grid of four `512x512` domain-warped FBM tiles, then disposes the temporary bake mesh. Channels `R, G` store two slightly flow-shifted phases of ionized nebula FBM; `B, A` store two phases of denser dust FBM. At runtime each cloud picks a tile (`0..3`), random X/Y UV flips (16 base variations), slow rotation, and a subtle sine blend (`vMorph`) between the two phase channels, all in **one `texture2D()` lookup** (with a small UV inset per tile so bilinear filtering never bleeds across seams).
- **Vertex-stage culling:** Cloud vertex shaders check view-space depth `viewZ = -mvCenter.z` and effective opacity. Any cloud behind the camera, inside its near-fade cutoff (`viewZ <= 7.5` for gas, `10.0` for dark/dense dust), or faded out gets collapsed offscreen (`gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return;`) so it emits zero fragments. Nearby clouds also shrink slightly as they fade out (`mix(0.72, 1.0, nearFade)`), cutting overdraw right before the camera passes through them.

### The four cloud layers

1. **Constellation nebulae (`buildNebulaClouds`, `AdditiveBlending`, `renderOrder = -2`):** For each constellation, calculates the median member distance `spread`, drops 2 soft core puffs around the centroid, and uses farthest-point sampling (4 to 11 anchors scaled by `sqrt(count)`) over member stars so the glowing gas follows each cluster's actual 3D shape instead of looking like a round blob. Also places 10 soft rose/indigo wisps around `(0, 0, 0)`.
2. **Semantic bridge gas rivers (`buildBridgeGasClouds`, `AdditiveBlending`, `renderOrder = -2`):** Places 6-14 color-blended gas puffs along each curved quadratic Bézier bridge from `clusters.json`, weighted by 1024-D similarity. Paired with GPU-animated drifting bridge dust (`buildBridgeDust`) and instanced flat-shaded rocky debris (`buildAsteroidBelt`, built from a perturbed 80-triangle icosahedron).
3. **Dark absorption rifts (`buildDarkDustClouds`, `NormalBlending`, `renderOrder = -1`):** ~100 dark clouds flanking clusters, strong bridges, and the mid-plane. Drawing with normal blending over the additive gas and skybox carves dark contrast lanes behind the stars.
4. **Dense semi-opaque colored dust banks (`buildDenseClouds`, `NormalBlending`, `renderOrder = 1`):** 24 higher-opacity clouds that visibly obstruct nebulae and stars behind them while staying richly colored rather than flat black (16 cluster-tinted banks flanking the 12 largest clusters, 5 darker Bok-globule knots along strong bridges, and 3 midground parallax banks, with a keep-out zone around `(0, 0, 0)`).

To give those 24 dense clouds a sculpted 3D look without expensive raymarching, `DENSE_CLOUD_VERTEX_SHADER` projects the 3D vector toward each cloud's light anchor (its host constellation blended toward `(0, 0, 0)`) into the billboard's rotated UV space. The fragment shader takes two atlas samples: one at `vAtlasUv` and one offset slightly toward the light (`vAtlasUv + vLightUvStep`). Their finite difference (`f - fLight`) lights ridges facing the stars in deep constellation hues while shadowed folds drop dark. Each quad is also slightly elongated (`1.18x-1.60x`) and has its radial falloff warped by FBM noise so edges break up instead of looking circular.

Because all 100k stars draw in one additive `THREE.Points` pass (`depthWrite: false`, `renderOrder = 2`), real foreground/background star obstruction is handled right inside `STAR_VERTEX_SHADER` with zero extra draw calls. `buildDenseClouds` packs the 24 cloud centers, occlusion radii, and filter-adjusted alphas into a single `uniform vec4 uDenseClouds[24]` array (`w = floor(radius * 10) + alpha`). For each star, the vertex shader tests the camera-to-star ray against the 24 volumes:
- Stars in front of a cloud stay at 100% brightness and shine right across its face.
- Stars behind a cloud dim smoothly (up to 92% in the core) and shift slightly warmer amber through the wispy edges (`starCol * vec3(1.12, 0.72, 0.50)`), mimicking interstellar dust reddening.
- Hovered/selected stars skip occlusion, and flying close to a cloud parts both the cloud visual and its star occlusion together (`smoothstep(10, 34, t)`).

### Pre-baked skybox and custom bloom

- **Cubemap skybox (`buildCosmicSky`):** The tilted Milky Way band, dark central dust lane, distant nebula pockets, and 6 inclined spiral galaxies are baked once at startup with `THREE.CubeCamera` into a `WebGLCubeRenderTarget` (`1024` per face on desktop, `512` on smaller viewports). Storing `sqrt(detail)` avoids 8-bit color banding across the dark sky in `RGBA8`, turning 28 octaves of 3D FBM per pixel into a single `textureCube()` lookup plus an analytical zenith gradient.
- **Isotropic mip-chain bloom (`web/src/bloom.ts`):** Three.js's built-in `UnrealBloomPass` uses separable horizontal/vertical blurs that create noticeable square halos around dense clusters. `MipBloomPass` replaces it with a 6-mip half-float pyramid using a soft-knee Karis-weighted prefilter, a hue-preserving HDR cap (`uCap / (uCap + luma)`), Jimenez's 13-tap isotropic downsample, and an additive 9-tap tent upsample.

## Spatial picking, search, and mobile details

- **2-level CSR spatial grid (`web/src/spatial.ts`):** Linear raycasting over 100k points on every `pointermove` eats 5-12 ms/frame on laptops. `createSpatialIndex` packs star indices into a flat `16x10x16` grid inside `4x2x4` coarse blocks using typed `Int32Array` prefix sums (~413 KB, zero per-cell JS arrays). Ray picking tests ~500 stars instead of 100k (`< 0.1 ms`), and Chebyshev-shell expansion with exact lower-bound pruning powers `"Next nearby star"` and the 6 curved filaments drawn around any selected star.
- **Lazy debounced search (`web/src/main.ts`):** Lowercase search haystacks (`domain + title + snippet + url`) are only built once the search input is focused, saving ~35 MB on initial load. Typing is debounced (`150 ms`) and writes into one reused `Uint8Array` mask while tracking the top-scoring match in a single $O(N)$ pass.
- **Labels and mobile framing (`web/src/ui.ts`, `web/src/scene.ts`):** Cluster labels cache their DOM dimensions once, scale from `1.0x` (near) down to `0.62x` (far) with depth-ordered `z-index`, and run greedy 2D AABB decluttering with anti-flicker hysteresis so pills never pile up or clip off screen edges. On portrait phones (`aspect < 0.9`), the overview camera pulls back so the galaxy fits horizontally, and opening a Star Preview Card uses `camera.setViewOffset()` to smoothly shift the projection center upward above the card while `OrbitControls` still orbits cleanly around the star itself.

## Running locally and deploying

Requires Python 3.11+ with [`uv`](https://docs.astral.sh/uv/) (CUDA GPU recommended for `embed.py`) and Node.js 20+.

### Data pipeline

```bash
uv sync

# Harvest multilingual candidates (set HF_TOKEN to avoid HF rate limits)
export HF_TOKEN=hf_...
uv run harvest_more.py --goal 50000 --langs en nld spa fra deu
uv run concat_candidates.py

# Verify live HTML pages (defaults to next unverified file in data/candidates/)
uv run verify.py data/candidates/allrows.parquet
uv run concat_verified.py --out data/verified/final_verified.parquet

# Clean, embed, and cluster into 24 constellations
uv run curate.py data/verified/final_verified.parquet --out data/curated/final_curated.parquet

# Optional: compare clustering methods or sample-audit a cluster
uv run eval_curate.py data/verified/final_verified.parquet --only B --samples 5

# Project to 3D and export web assets to data/galaxies/final_galaxy/
uv run layout_3d.py data/curated/final_curated.parquet
```

### Frontend & Cloudflare deployment

Pass `GALAXY=<folder>` to pick a snapshot under `data/galaxies/` (otherwise `web/vite.config.ts` defaults to the last snapshot alphabetically).

```bash
cd web
npm install

# Dev server (press D for the dev-only visual tuning + camera coordinate panel)
GALAXY=final_galaxy npm run dev

# Production build (debug.ts is tree-shaken out of dist/)
GALAXY=final_galaxy npm run build

# Local preview of production build
GALAXY=final_galaxy npm run preview

# Deploy static assets via web/wrangler.jsonc
npx wrangler deploy
```
