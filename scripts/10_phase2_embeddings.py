"""Phase 2 — Step 10: Telugu Word Embeddings (Word2Vec CBOW/Skip-gram vs. FastText)."""

from __future__ import annotations

import argparse
import gc
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from gensim.models import FastText, KeyedVectors, Word2Vec
from sklearn.manifold import TSNE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import build_script_char_class, ensure_dirs, load_config, resolve_path, save_json, setup_logger


class TeluguSentenceStream:
    """Memory-efficient streaming iterator yielding clean Telugu lexical tokens per sentence."""

    def __init__(self, path: Path, token_re: re.Pattern[str], max_sentences: int | None = None) -> None:
        self.path = path
        self.token_re = token_re
        self.max_sentences = max_sentences

    def __iter__(self):
        with self.path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if self.max_sentences is not None and idx >= self.max_sentences:
                    break
                toks = self.token_re.findall(line)
                if len(toks) >= 2:
                    yield toks


def cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def evaluate_analogies(kv: KeyedVectors, analogies: list[tuple[str, str, str, str, str]]) -> dict:
    """Evaluate 3CosAdd word analogies (a is to b as c is to expected)."""
    tested = 0
    top1 = 0
    top5 = 0
    details = []
    for category, a, b, c, expected in analogies:
        if any(w not in kv for w in (a, b, c, expected)):
            details.append({
                "category": category,
                "query": f"{a} : {b} :: {c} : ?",
                "expected": expected,
                "status": "skipped_oov",
                "top5": [],
            })
            continue
        tested += 1
        preds = [w for w, _ in kv.most_similar(positive=[b, c], negative=[a], topn=5)]
        hit1 = preds[0] == expected if preds else False
        hit5 = expected in preds
        if hit1:
            top1 += 1
        if hit5:
            top5 += 1
        details.append({
            "category": category,
            "query": f"{a} : {b} :: {c} : ?",
            "expected": expected,
            "status": "hit_top1" if hit1 else ("hit_top5" if hit5 else "miss"),
            "top5": preds,
        })
    return {
        "tested": tested,
        "total": len(analogies),
        "top1_hits": top1,
        "top5_hits": top5,
        "top1_acc_pct": round(100.0 * top1 / tested, 2) if tested else 0.0,
        "top5_acc_pct": round(100.0 * top5 / tested, 2) if tested else 0.0,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Step 10: Word2Vec & FastText Embeddings.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    p2_paths = cfg["phase2"]["paths"]
    emb_cfg = cfg["phase2"]["embeddings"]
    logger = setup_logger("10_phase2_embeddings", resolve_path(p2_paths["logs_dir"]) / "10_embeddings.log")

    script_class = build_script_char_class(cfg, include_digits=False)
    token_re = re.compile(rf"[{script_class}]+")

    splits_dir = resolve_path(p2_paths["splits_dir"])
    models_dir = resolve_path(p2_paths["models_dir"])
    train_path = splits_dir / "train.txt"
    test_path = splits_dir / "test.txt"

    stream = TeluguSentenceStream(train_path, token_re)
    vec_size = int(emb_cfg["vector_size"])
    window = int(emb_cfg["window"])
    min_count = int(emb_cfg["min_count"])
    epochs = int(emb_cfg["epochs"])
    workers = int(emb_cfg["workers"])
    seed = int(cfg["phase2"]["seed"])

    # 1. Word2Vec CBOW
    t0 = time.perf_counter()
    logger.info(f"Training Word2Vec CBOW (dim={vec_size}, window={window}, min_count={min_count}, epochs={epochs}) ...")
    cbow = Word2Vec(
        sentences=stream,
        vector_size=vec_size,
        window=window,
        min_count=min_count,
        sg=0,
        negative=5,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )
    cbow_time = round(time.perf_counter() - t0, 2)
    cbow_kv_path = models_dir / "w2v_cbow.kv"
    cbow.wv.save(str(cbow_kv_path))
    cbow_vocab = len(cbow.wv)
    logger.info(f"Word2Vec CBOW done in {cbow_time}s | vocab={cbow_vocab:,}")
    del cbow
    gc.collect()

    # 2. Word2Vec Skip-gram
    t0 = time.perf_counter()
    logger.info("Training Word2Vec Skip-gram ...")
    w2v_sg = Word2Vec(
        sentences=stream,
        vector_size=vec_size,
        window=window,
        min_count=min_count,
        sg=1,
        negative=5,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )
    w2v_sg_time = round(time.perf_counter() - t0, 2)
    w2v_sg_kv_path = models_dir / "w2v_skipgram.kv"
    w2v_sg.wv.save(str(w2v_sg_kv_path))
    w2v_sg_vocab = len(w2v_sg.wv)
    logger.info(f"Word2Vec Skip-gram done in {w2v_sg_time}s | vocab={w2v_sg_vocab:,}")
    del w2v_sg
    gc.collect()

    # 3. FastText Skip-gram (bucket=200k keeps RAM compact while preserving subword n-grams)
    t0 = time.perf_counter()
    min_n = int(emb_cfg["fasttext_min_n"])
    max_n = int(emb_cfg["fasttext_max_n"])
    logger.info(f"Training FastText Skip-gram (min_n={min_n}, max_n={max_n}, bucket=200000) ...")
    ft = FastText(
        sentences=stream,
        vector_size=vec_size,
        window=window,
        min_count=min_count,
        sg=1,
        negative=5,
        min_n=min_n,
        max_n=max_n,
        bucket=200000,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )
    ft_time = round(time.perf_counter() - t0, 2)
    ft_model_path = models_dir / "fasttext_sg.model"
    ft.save(str(ft_model_path))
    ft_vocab = len(ft.wv)
    logger.info(f"FastText Skip-gram done in {ft_time}s | vocab={ft_vocab:,}")

    # Load KeyedVectors for evaluation
    cbow_kv = KeyedVectors.load(str(cbow_kv_path), mmap="r")
    sg_kv = KeyedVectors.load(str(w2v_sg_kv_path), mmap="r")
    ft_kv = ft.wv

    # Evaluation A: Held-out Test OOV Coverage + Rare Hapax Inflection Test
    logger.info("Evaluating OOV coverage on held-out test split ...")
    test_word_counts: Counter[str] = Counter()
    for toks in TeluguSentenceStream(test_path, token_re):
        test_word_counts.update(toks)
    total_test_tokens = sum(test_word_counts.values())
    unique_test_types = len(test_word_counts)

    w2v_oov_tokens = sum(c for w, c in test_word_counts.items() if w not in sg_kv)
    w2v_oov_types = sum(1 for w in test_word_counts if w not in sg_kv)
    # FastText computes vectors for any Telugu word containing valid character n-grams
    ft_oov_tokens = 0
    for w, c in test_word_counts.items():
        if w not in ft_kv:
            try:
                vec = ft_kv.get_vector(w)
                if np.linalg.norm(vec) == 0.0:
                    ft_oov_tokens += c
            except KeyError:
                ft_oov_tokens += c

    # Pick real OOV inflected words from test set for qualitative morphology proof
    oov_examples = []
    for w, c in test_word_counts.most_common():
        if w not in sg_kv and len(w) >= 6:
            try:
                neighbors = [nw for nw, _ in ft_kv.most_similar(w, topn=5)]
                oov_examples.append({
                    "oov_word": w,
                    "test_freq": c,
                    "w2v_status": "OOV (No Vector)",
                    "fasttext_top5_neighbors": neighbors,
                })
                if len(oov_examples) >= 10:
                    break
            except Exception:
                continue

    # Evaluation B: Morphological Root-Inflection Similarity
    morph_pairs = [
        ("గ్రామం", "గ్రామానికి"),
        ("గ్రామం", "గ్రామంలో"),
        ("జిల్లా", "జిల్లాలో"),
        ("తెలంగాణ", "తెలంగాణలో"),
        ("భాష", "భాషలో"),
        ("భారతదేశం", "భారతదేశంలో"),
        ("నది", "నదులు"),
        ("విద్య", "విద్యార్థులు"),
        ("రాష్ట్రం", "రాష్ట్రంలో"),
        ("పుస్తకం", "పుస్తకాలు"),
    ]
    morph_results = []
    for root_w, infl_w in morph_pairs:
        w2v_sim = (
            round(cosine_sim(sg_kv[root_w], sg_kv[infl_w]), 4)
            if (root_w in sg_kv and infl_w in sg_kv)
            else None
        )
        cbow_sim = (
            round(cosine_sim(cbow_kv[root_w], cbow_kv[infl_w]), 4)
            if (root_w in cbow_kv and infl_w in cbow_kv)
            else None
        )
        ft_sim = round(cosine_sim(ft_kv.get_vector(root_w), ft_kv.get_vector(infl_w)), 4)
        morph_results.append({
            "root": root_w,
            "inflection": infl_w,
            "cbow_cos": cbow_sim,
            "skipgram_cos": w2v_sim,
            "fasttext_cos": ft_sim,
        })

    # Evaluation C: Nearest Neighbors for Anchor Words
    anchor_words = [
        "తెలంగాణ", "హైదరాబాద్", "భారతదేశం", "గ్రామం", "భాష",
        "నది", "రాజు", "విద్య", "క్రీడలు", "సినిమా",
    ]
    neighbors_table = {}
    for w in anchor_words:
        neighbors_table[w] = {
            "cbow": [(nw, round(float(s), 4)) for nw, s in cbow_kv.most_similar(w, topn=8)] if w in cbow_kv else [],
            "skipgram": [(nw, round(float(s), 4)) for nw, s in sg_kv.most_similar(w, topn=8)] if w in sg_kv else [],
            "fasttext": [(nw, round(float(s), 4)) for nw, s in ft_kv.most_similar(w, topn=8)],
        }

    # Evaluation D: Curated Telugu Word Analogies
    analogies = [
        ("Capital-State", "హైదరాబాద్", "తెలంగాణ", "చెన్నై", "తమిళనాడు"),
        ("Capital-State", "హైదరాబాద్", "తెలంగాణ", "బెంగళూరు", "కర్ణాటక"),
        ("Capital-State", "హైదరాబాద్", "తెలంగాణ", "ముంబై", "మహారాష్ట్ర"),
        ("Capital-Country", "ఢిల్లీ", "భారతదేశం", "టోక్యో", "జపాన్"),
        ("Capital-Country", "ఢిల్లీ", "భారతదేశం", "లండన్", "ఇంగ్లాండ్"),
        ("Capital-Country", "ఢిల్లీ", "భారతదేశం", "బీజింగ్", "చైనా"),
        ("Gender-Royalty", "రాజు", "రాణి", "తండ్రి", "తల్లి"),
        ("Gender-Royalty", "పురుషుడు", "స్త్రీ", "రాజు", "రాణి"),
        ("Gender-Family", "అన్న", "తమ్ముడు", "అక్క", "చెల్లెలు"),
        ("Plurality", "గ్రామం", "గ్రామాలు", "నగరం", "నగరాలు"),
        ("Plurality", "జిల్లా", "జిల్లాలు", "రాష్ట్రం", "రాష్ట్రాలు"),
        ("Plurality", "నది", "నదులు", "పర్వతం", "పర్వతాలు"),
        ("Language-Region", "తెలుగు", "ఆంధ్రప్రదేశ్", "తమిళం", "తమిళనాడు"),
        ("Language-Region", "తెలుగు", "ఆంధ్రప్రదేశ్", "కన్నడ", "కర్ణాటక"),
        ("Time-Order", "జనవరి", "ఫిబ్రవరి", "మార్చి", "ఏప్రిల్"),
        ("Time-Order", "సోమవారం", "మంగళవారం", "బుధవారం", "గురువారం"),
    ]
    analogy_eval = {
        "cbow": evaluate_analogies(cbow_kv, analogies),
        "skipgram": evaluate_analogies(sg_kv, analogies),
        "fasttext": evaluate_analogies(ft_kv, analogies),
    }

    # Evaluation E: 2D t-SNE Semantic Clusters (FastText)
    clusters = {
        "States & Cities": [
            "తెలంగాణ", "ఆంధ్రప్రదేశ్", "హైదరాబాద్", "విజయవాడ", "విశాఖపట్నం",
            "వరంగల్", "తిరుపతి", "కర్ణాటక", "తమిళనాడు", "భారతదేశం", "ఢిల్లీ", "చెన్నై",
        ],
        "Geography & Nature": [
            "నది", "గోదావరి", "కృష్ణా", "సముద్రం", "పర్వతం", "అడవి",
            "వర్షం", "భూమి", "చెట్టు", "నీరు", "ఆకాశం", "సూర్యుడు",
        ],
        "Society & Administration": [
            "గ్రామం", "మండలం", "జిల్లా", "రాష్ట్రం", "ప్రభుత్వం", "రాజధాని",
            "ఎన్నికలు", "చట్టం", "రాజ్యాంగం", "పార్లమెంటు", "పోలీసు", "న్యాయస్థానం",
        ],
        "Culture & Education": [
            "తెలుగు", "భాష", "సాహిత్యం", "కవిత్వం", "పాఠశాల", "విశ్వవిద్యాలయం",
            "విద్యార్థి", "పుస్తకం", "సంగీతం", "సినిమా", "నాట్యం", "కళ",
        ],
        "People & Kinship": [
            "రాజు", "రాణి", "తండ్రి", "తల్లి", "కుమారుడు", "కుమార్తె",
            "గురువు", "రైతు", "కవి", "మంత్రి", "అధ్యక్షుడు", "శాస్త్రవేత్త",
        ],
        "Time & Numbers": [
            "సంవత్సరం", "నెల", "రోజు", "శతాబ్దం", "జనవరి", "ఫిబ్రవరి",
            "మార్చి", "ఆగస్టు", "ఒకటి", "రెండు", "మూడు", "వంద",
        ],
    }
    tsne_words = []
    tsne_labels = []
    tsne_vecs = []
    for cat, wlist in clusters.items():
        for w in wlist:
            tsne_words.append(w)
            tsne_labels.append(cat)
            tsne_vecs.append(ft_kv.get_vector(w))

    tsne_arr = np.vstack(tsne_vecs)
    coords = TSNE(n_components=2, perplexity=12, random_state=seed, init="pca", learning_rate="auto").fit_transform(tsne_arr)
    tsne_points = [
        {"word": w, "cluster": cat, "x": round(float(xy[0]), 4), "y": round(float(xy[1]), 4)}
        for w, cat, xy in zip(tsne_words, tsne_labels, coords)
    ]

    summary = {
        "training_stats": {
            "vector_size": vec_size,
            "window": window,
            "min_count": min_count,
            "epochs": epochs,
            "cbow": {"vocab_size": cbow_vocab, "train_time_sec": cbow_time},
            "skipgram": {"vocab_size": w2v_sg_vocab, "train_time_sec": w2v_sg_time},
            "fasttext": {"vocab_size": ft_vocab, "min_n": min_n, "max_n": max_n, "bucket": 200000, "train_time_sec": ft_time},
        },
        "test_oov_coverage": {
            "test_total_tokens": total_test_tokens,
            "test_unique_types": unique_test_types,
            "word2vec_oov_tokens": w2v_oov_tokens,
            "word2vec_oov_token_pct": round(100.0 * w2v_oov_tokens / total_test_tokens, 3),
            "word2vec_oov_types": w2v_oov_types,
            "word2vec_oov_type_pct": round(100.0 * w2v_oov_types / unique_test_types, 3),
            "fasttext_oov_tokens": ft_oov_tokens,
            "fasttext_oov_token_pct": round(100.0 * ft_oov_tokens / total_test_tokens, 4),
        },
        "oov_recovery_examples": oov_examples,
        "morphological_similarity": morph_results,
        "nearest_neighbors": neighbors_table,
        "analogy_evaluation": analogy_eval,
        "tsne_projection": tsne_points,
    }

    out_path = resolve_path(p2_paths["metrics_dir"]) / "embeddings_summary.json"
    save_json(summary, out_path)
    logger.info(
        f"Saved embeddings evaluation to {out_path} | "
        f"W2V OOV={summary['test_oov_coverage']['word2vec_oov_token_pct']}% vs "
        f"FastText OOV={summary['test_oov_coverage']['fasttext_oov_token_pct']}%"
    )


if __name__ == "__main__":
    main()
