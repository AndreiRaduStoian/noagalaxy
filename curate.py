import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from stopwordsiso import stopwords
import torch

from embed import (
    DEFAULT_MODEL,
    align_languages,
    filter_junk,
    get_embeddings,
    url_path_tokens,
    uses_e5_prefix,
)

TOKEN_PATTERN = r"(?u)\b[^\W\d_]{3,}\b"
TOKEN_RE = re.compile(r"[^\W\d_]{3,}")

STOP_LANGS = ("en", "nl", "de", "fr", "es", "it", "pt")

BASE_STOP_WORDS = frozenset(
    {
        "noa",
        "http",
        "https",
        "www",
        "html",
        "php",
        "htm",
        "asp",
        "aspx",
        "com",
        "org",
        "net",
        "index",
        "page",
        "view",
        "article",
        "post",
        "blog",
        "news",
        "nieuws",
        "archive",
        "category",
        "tag",
        "default",
        "wikipedia",
    }
)

# 24 constellations: (display_name, query_topic, sub_queries).
# Keeping display_name separate from query_topic lets us polish UI labels without shifting E5 clusters.
SEED_ANCHORS: list[tuple[str, str, list[str]]] = [
    (
        "Music",
        "Music & Concerts",
        [
            "live music concert, jazz festival, classical violin, orchestra, chamber ensemble, recital, acoustic performance",
            "pop singer, song lyrics, album release, Juan Gabriel El Noa-Noa, Achinoam Nini, Latin music, vocalist, single",
            "rock band, metal album, indie music, punk, electronic DJ, Scardust, guitarist, drummer, music review",
        ],
    ),
    (
        "Football",
        "Football & Soccer",
        [
            "football, soccer, club, PSV, Ajax, Club Brugge, Champions League, Noa Lang, striker, transfer, Eredivisie, goals",
            "football match, soccer team, goalkeeper, midfielder, league standings, cup final, women football, coach",
        ],
    ),
    (
        "World Sports",
        "Sports & Athletics",
        [
            "basketball, NBA, Boston Celtics, Raptors, Noa Dalzell, NHL, ice hockey, draft pick, playoffs, points, rebounds",
            "rugby union, rugby match, volleyball, handball, field hockey, Noa Nakaitaci, sports club, championship",
            "darts, Noa-Lynn van Leuven, padel, tennis, surfing, swimming, judo, karate, karting, athletics, podium, tournament",
        ],
    ),
    (
        "Film",
        "Film & Cinema",
        [
            "movies, cinema, film review, director, actress, box office, drama, thriller, horror film, film festival",
            "television series, Netflix show, streaming drama, episodes, season premiere, cast, sitcom, documentary",
        ],
    ),
    (
        "Planet of the Apes",
        "Planet of the Apes",
        [
            "Kingdom of the Planet of the Apes, Owen Teague, Caesar, chimpanzee clan, Wes Ball movie review, ape tribe",
        ],
    ),
    (
        "El Diario de Noa",
        "The Notebook & Romance",
        [
            "El diario de Noa, The Notebook, Nicholas Sparks, Ryan Gosling, Rachel McAdams, Allie, romantic drama film",
        ],
    ),
    (
        "Celebrity Press",
        "Jennifer Lopez & Ojani",
        [
            "Jennifer Lopez, Ojani Noa, ex-husband, Ben Affleck, Marc Anthony, celebrity marriage, divorce, tabloid",
        ],
    ),
    (
        "Middle East Headlines",
        "Argamani & Hostages",
        [
            "Noa Argamani, Hamas, Gaza hostages, Nova festival, Israeli military rescue, Nuseirat, October 7, Almog Meir",
        ],
    ),
    (
        "Israel & Heritage",
        "Israel & Jewish Culture",
        [
            "Israel, Tel Aviv, Jerusalem, Israeli politics, Haaretz, Noa Tishby, Noa Landau, Middle East peace, society",
            "Eurovision Song Contest, Noa Kirel, Unicorn, Israeli singer, Israeli pop competition",
            "Judaism, Jewish community, rabbi, synagogue, Torah, Bible, daughters of Zelophehad, Hoglah, Milcah, Mahlah, Hebrew",
        ],
    ),
    (
        "Literature",
        "Books & Literature",
        [
            "books, novels, fiction, thriller author, Michelle Gagnon, book review, reading list, publisher, bookstore",
            "children book, picture book, young adult novel, poetry, fairy tale, library, literary award, memoir",
        ],
    ),
    (
        "Paul Gauguin",
        "Paul Gauguin & Tahiti",
        [
            "Paul Gauguin, Noa Noa, Tahiti, Polynesia, post-impressionist painting, woodcuts, travel journal, art book",
        ],
    ),
    (
        "Art & Movement",
        "Art & Dance",
        [
            "contemporary dance, choreography, Noa Eshkol, Vertigo Dance, Noa Wertheim, ballet, theater performance, stage",
            "contemporary art, museum, art gallery, exhibition, painting, sculpture, photography, installation, curator",
        ],
    ),
    (
        "Style & Fragrance",
        "Fashion & Fragrance",
        [
            "Cacharel Noa perfume, eau de toilette, fragrance notes, cologne, scent, beauty cosmetics, skincare",
            "Messika diamond jewelry, bangle, bracelet, gold ring, necklace, earrings, luxury watch, fine jewelry",
            "fashion collection, clothing, dress, shoes, boots, handbag, boutique, street style, outfit, apparel",
        ],
    ),
    (
        "Living Spaces",
        "Home & Interior Design",
        [
            "Auping Noa bed, mattress, furniture, wooden table, sofa, chair, bedroom, dining room, woodworking",
            "interior design, architecture, home decor, lighting, lamp, renovation, minimalist house, real estate",
        ],
    ),
    (
        "Coastal Escapes",
        "Travel & Beaches",
        [
            "Noa Beach Club, Zrce Croatia, Pag island, Bora Bora, tropical beach, island vacation, nightlife resort",
            "hotel, boutique resort, villa, vacation rental, travel guide, sightseeing, city trip, tourism, national park",
        ],
    ),
    (
        "The Name Noa",
        "Baby Names & Meaning",
        [
            "baby names, name meaning, origin of the name Noa, Noah, girls names, boys names, pregnancy, newborn, birth announcement",
        ],
    ),
    (
        "Everyday Lives",
        "Family & Life Stories",
        [
            "family life, parents, mother, father, daughter, children, parenting, toddler, kids activities, birthday, wedding",
            "obituary, funeral, memorial tribute, Johnny Gaudreau, wife Meredith, survived by children, grandchildren, remembrance",
        ],
    ),
    (
        "Health & Psychology",
        "Health & Psychology",
        [
            "medicine, hospital, clinical study, doctor, medical treatment, disease, therapy, nursing, public health, covid",
            "mental health, psychology, counseling, anxiety, depression, Ixta Noa, Noa Kageyama, mindfulness, recovery, wellbeing",
            "Noa Pothoven, euthanasia, assisted dying, Dutch teenager, end of life care, bioethics, youth mental health",
        ],
    ),
    (
        "Tech & Ventures",
        "Tech & Business",
        [
            "technology, software engineering, AI assistant, Brilliant Labs Frame smart glasses, app, cybersecurity, hardware, startup",
            "business, marketing, CEO, company founder, corporate law, civil liberties, association, finance, entrepreneurship",
        ],
    ),
    (
        "Education",
        "Education & Schools",
        [
            "university, school, students, teachers, scholarship, college, classroom, graduation, academic research, degree",
            "scouting, Bevers, Hotsjietonia, summer camp, youth club, kids workshop, after-school program, daycare",
        ],
    ),
    (
        "Climate",
        "Climate & Policy",
        [
            "climate change, emissions, agriculture, He Waka Eke Noa, New Zealand farmers, sustainability, renewable energy",
            "government policy, parliament, election, public administration, environmental conservation, nature reserve, river ecosystem",
        ],
    ),
    (
        "Animal Kingdom",
        "Pets & Animals",
        [
            "dogs, perros, hond, cats, puppies, pet adoption, animal shelter, rescue dog, veterinary, pet care",
            "horses, equestrian, riding, birds, wildlife, zoo, aquarium, marine life, animal sanctuary",
        ],
    ),
    (
        "Anime & Games",
        "Gaming & Anime",
        [
            "anime, manga characters, Gundam Bright Hathaway, Patlabor, Ultraman, voice actor, light novel, cosplay, fandom wiki",
            "video games, RPG, Legend of Legaia, Nintendo, PlayStation, Steam, esports, game review, character guide",
        ],
    ),
    (
        "Gastronomy",
        "Food & Dining",
        [
            "restaurant, chef, dining, menu, gastronomy, craft beer, Omnipollo, wine, coffee cafe, bakery, culinary",
            "recipes, cooking, baking, cake, tarta, pastry, dessert, vegetables, cucumber concombre, organic gardening, kitchen",
        ],
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_parquet", type=Path)
    parser.add_argument("--min-cos", type=float, default=0.27, help="Min cosine similarity to assigned constellation")
    parser.add_argument("--min-margin", type=float, default=0.04, help="Min gap between top-1 and top-2 constellations")
    parser.add_argument("--high-cos", type=float, default=0.35, help="High-confidence cosine escape for sibling overlaps")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def build_stop_words() -> list[str]:
    words = set(BASE_STOP_WORDS) | set(ENGLISH_STOP_WORDS)
    for lang in STOP_LANGS:
        words |= stopwords(lang)
    return sorted(w for w in words if TOKEN_RE.fullmatch(w))


def encode_queries(queries: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    model_kwargs = {"torch_dtype": torch.float16} if use_cuda else {}
    try:
        model = SentenceTransformer(
            model_name, device=device, model_kwargs=model_kwargs, local_files_only=True
        )
    except OSError:
        model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)

    q_raw = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    q = q_raw - q_raw.mean(axis=0)
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def pool_constellations(sub_sims: np.ndarray, sub_parent: np.ndarray, k: int) -> np.ndarray:
    cs = np.full((len(sub_sims), k), -np.inf, dtype=np.float32)
    for c in range(k):
        cs[:, c] = sub_sims[:, sub_parent == c].max(axis=1)
    return cs


def seeded_e5_cluster(
    emb: np.ndarray,
    model_name: str = DEFAULT_MODEL,
    anchors: list[tuple[str, str, list[str]]] = SEED_ANCHORS,
    min_cos: float = 0.27,
    min_margin: float = 0.04,
    high_cos: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    names = [display for display, _, _ in anchors]
    k = len(names)

    sub_queries: list[str] = []
    sub_parent_list: list[int] = []
    q_prefix = "query: " if uses_e5_prefix(model_name) else ""
    for ci, (_, query_topic, subs) in enumerate(anchors):
        for s in subs:
            sub_queries.append(f"{q_prefix}{query_topic} — {s}")
            sub_parent_list.append(ci)
    sub_parent = np.asarray(sub_parent_list, dtype=np.int32)
    m = len(sub_queries)

    q = encode_queries(sub_queries, model_name)

    # Column-standardized zero-shot scores -> build focused multilingual sub-prototypes
    z = emb @ q.T
    z = (z - z.mean(axis=0)) / np.maximum(z.std(axis=0), 1e-6)

    top_n = min(200, max(40, len(emb) // (m * 4)))
    init_proto = np.empty((m, emb.shape[1]), dtype=np.float32)
    for s in range(m):
        top_idx = np.argpartition(z[:, s], -top_n)[-top_n:]
        v = emb[top_idx].mean(axis=0)
        init_proto[s] = v / max(float(np.linalg.norm(v)), 1e-12)

    # 2 damped refinement steps over confident members only (adapts to passage space without drifting)
    protos = init_proto.copy()
    for _ in range(2):
        sub_sims = emb @ protos.T
        best_s = np.argmax(sub_sims, axis=1)
        csims = pool_constellations(sub_sims, sub_parent, k)
        part = np.partition(csims, -2, axis=1)
        top1 = part[:, -1]
        mrg = part[:, -1] - part[:, -2]
        next_p = np.empty_like(protos)
        for s in range(m):
            mask = (best_s == s) & (top1 >= 0.25) & (mrg >= 0.03)
            if int(mask.sum()) >= 30:
                v = emb[mask].mean(axis=0)
                v /= max(float(np.linalg.norm(v)), 1e-12)
                blended = 0.60 * v + 0.40 * init_proto[s]
                next_p[s] = blended / max(float(np.linalg.norm(blended)), 1e-12)
            else:
                next_p[s] = init_proto[s]
        protos = next_p

    sub_sims = emb @ protos.T
    csims = pool_constellations(sub_sims, sub_parent, k)
    part = np.partition(csims, -2, axis=1)
    top1 = part[:, -1]
    margin = part[:, -1] - part[:, -2]
    raw_labels = np.argmax(csims, axis=1).astype(np.int32)

    keep = ((top1 >= min_cos) & (margin >= min_margin)) | ((top1 >= high_cos) & (margin >= 0.01))
    labels = np.where(keep, raw_labels, -1).astype(np.int32)

    # Constellation summary centroids (for diagnostics / centroid separation reporting)
    centers = np.zeros((k, emb.shape[1]), dtype=np.float32)
    for c in range(k):
        idx = np.flatnonzero(labels == c)
        v = emb[idx].mean(axis=0) if len(idx) else protos[sub_parent == c].mean(axis=0)
        centers[c] = v / max(float(np.linalg.norm(v)), 1e-12)

    return labels, centers, csims, top1, margin, names


def ctfidf_labels(df: pl.DataFrame, topic_ids: np.ndarray, k: int) -> tuple[list[str], list[str]]:
    has_title = "title" in df.columns
    titles = df["title"].to_list() if has_title else [""] * len(df)
    snippets = df["snippet"].to_list()
    urls = df["url"].to_list()

    buckets: list[list[str]] = [[] for _ in range(k)]
    for tid, title, snippet, url in zip(topic_ids, titles, snippets, urls):
        if tid < 0:
            continue
        buckets[int(tid)].append(f"{title or ''} {snippet or ''} {url_path_tokens(url)}")
    class_docs = [" ".join(b) for b in buckets]

    vec = CountVectorizer(
        token_pattern=TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=1,
        max_features=30_000,
        stop_words=build_stop_words(),
    )
    tf = vec.fit_transform(class_docs).toarray().astype(np.float64)
    terms = vec.get_feature_names_out()

    # BERTopic class-based TF-IDF: tf_tc * log(1 + avg_words_per_class / tf_t)
    tf_sum = tf.sum(axis=0)
    avg_len = max(float(tf.sum(axis=1).mean()), 1.0)
    idf = np.log1p(avg_len / np.maximum(tf_sum, 1.0))
    scores = tf * idf

    top5: list[str] = []
    top8: list[str] = []
    for t in range(k):
        order = np.argsort(scores[t])[::-1]
        picked: list[str] = []
        for idx in order:
            term = terms[idx]
            if any(term in p or p in term for p in picked):
                continue
            picked.append(term)
            if len(picked) == 8:
                break
        top5.append(", ".join(picked[:5]) if picked else f"topic {t}")
        top8.append(", ".join(picked[:8]) if picked else f"topic {t}")
    return top5, top8


def main() -> None:
    args = parse_args()
    out_path = args.out or (
        Path("data/curated") / args.input_parquet.name.replace("_verified", "_curated")
    )

    df = filter_junk(pl.read_parquet(args.input_parquet))
    emb = align_languages(get_embeddings(df, model_name=args.model), df)

    n_subs = sum(len(subs) for _, _, subs in SEED_ANCHORS)
    print(
        f"Categorizing {len(df):,} aligned embeddings into {len(SEED_ANCHORS)} constellations "
        f"({n_subs} sub-prototypes, min_cos={args.min_cos:.2f}, min_margin={args.min_margin:.2f}, "
        f"high_cos={args.high_cos:.2f})..."
    )
    topic_ids, _, csims, top1, margin, names = seeded_e5_cluster(
        emb,
        model_name=args.model,
        min_cos=args.min_cos,
        min_margin=args.min_margin,
        high_cos=args.high_cos,
    )
    k = len(names)

    # Softmax topic mixture weights from max-pooled constellation similarities
    logits = (csims - csims.max(axis=1, keepdims=True)) / 0.08
    exp_l = np.exp(logits)
    probs = (exp_l / exp_l.sum(axis=1, keepdims=True)).astype(np.float32)

    unassigned = topic_ids < 0
    safe_idx = np.where(unassigned, 0, topic_ids)
    topic_score = np.where(unassigned, 0.0, probs[np.arange(len(df)), safe_idx]).astype(np.float32)
    topic_weights = np.where(unassigned[:, None], 0.0, probs).astype(np.float32)

    _, top8_labels = ctfidf_labels(df, topic_ids, k)
    topic_terms = ["unassigned" if t < 0 else names[int(t)] for t in topic_ids]

    enriched = df.with_columns(
        pl.Series("topic_id", topic_ids, dtype=pl.Int32),
        pl.Series("topic_terms", topic_terms, dtype=pl.String),
        pl.Series("topic_score", topic_score, dtype=pl.Float32),
        pl.Series("topic_weights", topic_weights.tolist(), dtype=pl.List(pl.Float32)),
    )
    enriched.write_parquet(out_path, mkdir=True)

    langs = df["lang"].fill_null("").to_list()
    print(f"\n{'tid':>3} {'count':>6} {'cos':>5} {'mrg':>5} {'langs':<15} {'constellation':<24} top_terms")
    for t in range(k):
        idx = np.flatnonzero(topic_ids == t)
        if len(idx) == 0:
            continue
        lc = Counter(langs[int(i)] for i in idx)
        lang_str = " ".join(f"{lg}:{round(c / len(idx) * 100)}%" for lg, c in lc.most_common(2))
        print(
            f"{t:>3} {len(idx):>6} {top1[idx].mean():>5.2f} {margin[idx].mean():>5.2f} "
            f"{lang_str:<15} {names[t]:<24} {top8_labels[t]}"
        )
    n_unassigned = int(np.sum(unassigned))
    print(f"{-1:>3} {n_unassigned:>6} ({n_unassigned / len(df) * 100:.1f}% ambient stardust)")
    print(f"\nWrote {len(enriched):,} rows ({k} constellations) to {out_path}")


if __name__ == "__main__":
    main()
