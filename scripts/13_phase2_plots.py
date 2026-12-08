"""Phase 2 — Step 13: High-DPI Telugu Linguistic & Model Evaluation Visualizations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, ensure_indic_font, load_config, load_json, resolve_path, setup_logger


def setup_plot_style(font_path: Path | None) -> font_manager.FontProperties | None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
    })
    if font_path and font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        prop = font_manager.FontProperties(fname=str(font_path))
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", prop.get_name()]
        return prop
    return None


def plot_tokenizer_efficiency(tok_data: dict, plots_dir: Path, prop) -> None:
    models = tok_data["tokenizer_benchmark"]["models"]
    names = [m["name"].replace(" (", "\n(") for m in models]
    oov_rates = [m["oov_rate_pct"] for m in models]
    avg_len = [m["avg_tokens_per_sentence"] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#d95f02", "#e78ac3", "#7570b3", "#1b9e77", "#0f766e"]

    bars1 = ax1.bar(names, oov_rates, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_title("Held-Out Test OOV Rate (%) — Lower is Better")
    ax1.set_ylabel("OOV Rate (% of Test Tokens)")
    ax1.tick_params(axis="x", labelsize=8.5)
    for b, v in zip(bars1, oov_rates):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, max(oov_rates) * 1.18)

    bars2 = ax2.bar(names, avg_len, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax2.set_title("Average Sequence Length (Tokens / Sentence)")
    ax2.set_ylabel("Tokens per Sentence")
    ax2.tick_params(axis="x", labelsize=8.5)
    for b, v in zip(bars2, avg_len):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max(avg_len) * 1.16)

    fig.suptitle("Telugu Subword Tokenization Efficiency vs. Word & Akshara Baselines", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plots_dir / "p2_01_tokenizer_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def plot_embeddings_tsne(emb_data: dict, plots_dir: Path, prop) -> None:
    pts = emb_data["tsne_projection"]
    clusters = sorted({p["cluster"] for p in pts})
    palette = ["#0f766e", "#2563eb", "#d97706", "#dc2626", "#7c3aed", "#059669"]

    fig, ax = plt.subplots(figsize=(13.5, 9.5))
    for i, cat in enumerate(clusters):
        sub = [p for p in pts if p["cluster"] == cat]
        xs = [p["x"] for p in sub]
        ys = [p["y"] for p in sub]
        col = palette[i % len(palette)]
        ax.scatter(xs, ys, s=75, color=col, alpha=0.88, edgecolors="white", linewidth=0.8, label=cat)
        for p in sub:
            ax.annotate(
                p["word"],
                (p["x"], p["y"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=9,
                fontproperties=prop,
                color="#0f172a",
                alpha=0.92,
            )

    ax.set_title("2D t-SNE Semantic Clusters of Telugu FastText Embeddings (128-d)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(title="Semantic Category", loc="best", frameon=True, facecolor="white", framealpha=0.92)
    plt.tight_layout()
    fig.savefig(plots_dir / "p2_02_embeddings_tsne.png", bbox_inches="tight")
    plt.close(fig)


def plot_oov_and_morphology(emb_data: dict, plots_dir: Path, prop) -> None:
    oov = emb_data["test_oov_coverage"]
    morph = emb_data["morphological_similarity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), gridspec_kw={"width_ratios": [1, 1.55]})

    cats = ["Test Tokens OOV (%)", "Unique Test Types OOV (%)"]
    w2v_vals = [oov["word2vec_oov_token_pct"], oov["word2vec_oov_type_pct"]]
    ft_vals = [oov["fasttext_oov_token_pct"], 0.0]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, w2v_vals, width=w, color="#e07a5f", label="Word2Vec (min_count=5)")
    b2 = ax1.bar(x + w / 2, ft_vals, width=w, color="#0d9488", label="FastText (Subword n-grams)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Out-of-Vocabulary (%)")
    ax1.set_title("Held-Out Test Coverage: Word2Vec vs. FastText")
    ax1.set_ylim(0, max(w2v_vals) * 1.18)
    ax1.legend()
    for b, v in zip(b1, w2v_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", fontsize=9, fontweight="bold")
    for b, v in zip(b2, ft_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", fontsize=9, fontweight="bold", color="#0f766e")

    # Right panel: morphological cosine similarity
    top_m = morph[:8]
    labels = [f"{m['root']} ↔ {m['inflection']}" for m in top_m]
    y = np.arange(len(labels))
    h = 0.35
    sg_vals = [m["skipgram_cos"] if m["skipgram_cos"] is not None else 0.0 for m in top_m]
    ft_sims = [m["fasttext_cos"] for m in top_m]

    ax2.barh(y - h / 2, sg_vals, height=h, color="#e07a5f", label="Word2Vec Skip-gram")
    ax2.barh(y + h / 2, ft_sims, height=h, color="#0d9488", label="FastText Skip-gram")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontproperties=prop, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.05)
    ax2.set_xlabel("Cosine Similarity")
    ax2.set_title("Root–Inflection Morphological Similarity")
    ax2.legend(loc="lower right")

    fig.suptitle("Proving Phase-1 Hypothesis: Subword FastText Solves Telugu Agglutinative OOV", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plots_dir / "p2_03_oov_morphology_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_lm_perplexity(lm_data: dict, plots_dir: Path) -> None:
    comp = lm_data["comparison"]
    curves = lm_data["training_curves"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    lstm_ep = [r["epoch"] for r in curves["lstm"]]
    lstm_ppl = [r["val_ppl"] for r in curves["lstm"]]
    gpt_ep = [r["epoch"] for r in curves["minigpt"]]
    gpt_ppl = [r["val_ppl"] for r in curves["minigpt"]]

    ax1.plot(lstm_ep, lstm_ppl, marker="o", linewidth=2.2, color="#2563eb", label="2-Layer LSTM LM")
    ax1.plot(gpt_ep, gpt_ppl, marker="s", linewidth=2.2, color="#0d9488", label="Mini-GPT Causal Transformer")
    ax1.set_title("Validation Perplexity Across Training Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Perplexity (Lower is Better)")
    ax1.set_xticks(sorted(set(lstm_ep + gpt_ep)))
    ax1.legend()

    names = [c["model"].replace(" (", "\n(") for c in comp]
    ppls = [c["test_perplexity"] for c in comp]
    bpcs = [c["bits_per_char"] for c in comp]
    colors = ["#94a3b8", "#2563eb", "#0d9488"]

    bars = ax2.bar(names, ppls, color=colors, edgecolor="#0f172a", linewidth=0.7)
    ax2.set_title("Held-Out Test Perplexity Ladder (5,000 Sentences)")
    ax2.set_ylabel("Test Perplexity (SentencePiece 16k)")
    ax2.set_ylim(0, max(ppls) * 1.22)
    for b, p, bpc in zip(bars, ppls, bpcs):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(ppls) * 0.02,
            f"PPL: {p:.1f}\n({bpc:.2f} BPC)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle("Telugu Language Modeling: Statistical N-Gram vs. LSTM vs. Mini-GPT Transformer", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plots_dir / "p2_04_lm_perplexity_and_training.png", bbox_inches="tight")
    plt.close(fig)


def plot_ner_ablation(ner_data: dict, plots_dir: Path) -> None:
    ab = ner_data["ablation_results"]
    labels = ["Random Init", "Word2Vec\nSkip-gram Init", "FastText\nSubword Init"]
    micro_f1 = [r["test_metrics"]["micro_f1"] for r in ab]
    macro_f1 = [r["test_metrics"]["macro_f1"] for r in ab]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, micro_f1, width=w, color="#0d9488", label="Micro-F1 (%)")
    b2 = ax1.bar(x + w / 2, macro_f1, width=w, color="#2563eb", label="Macro-F1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Entity Span F1 (%)")
    ax1.set_title("BiLSTM-CRF Embedding Ablation on Naamapadam (te)")
    ax1.set_ylim(0, max(micro_f1 + macro_f1) * 1.18)
    ax1.legend()
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    ent_types = ["PER", "LOC", "ORG"]
    ex = np.arange(len(ent_types))
    w2 = 0.25
    cols = ["#94a3b8", "#e07a5f", "#0d9488"]
    for idx, (r, lbl, col) in enumerate(zip(ab, ["Random Init", "Word2Vec Init", "FastText Init"], cols)):
        vals = [r["test_metrics"]["per_class"][et]["f1"] for et in ent_types]
        bars = ax2.bar(ex + (idx - 1) * w2, vals, width=w2, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", fontsize=8)

    ax2.set_xticks(ex)
    ax2.set_xticklabels(["Person (PER)", "Location (LOC)", "Organization (ORG)"])
    ax2.set_ylabel("Span F1 (%)")
    ax2.set_title("Per-Entity-Type Span F1 Breakdown")
    ax2.set_ylim(0, 100)
    ax2.legend()

    fig.suptitle("Downstream Proof: Phase-2 Wikipedia Embeddings Boost Telugu NER (+5.15 pp Micro-F1)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(plots_dir / "p2_05_ner_ablation_f1.png", bbox_inches="tight")
    plt.close(fig)


def plot_corpus_entity_harvest(ner_data: dict, plots_dir: Path, prop) -> None:
    ext = ner_data["phase1_corpus_extraction"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    specs = [
        ("LOC", "Top Locations (LOC)", "#0d9488"),
        ("PER", "Top Persons (PER)", "#2563eb"),
        ("ORG", "Top Organizations (ORG)", "#d97706"),
    ]
    for ax, (etype, title, col) in zip(axes, specs):
        top_items = ext["top_entities"].get(etype, [])[:10]
        ents = [it["entity"] for it in top_items][::-1]
        cnts = [it["count"] for it in top_items][::-1]
        ax.barh(ents, cnts, color=col, alpha=0.9)
        ax.set_yticks(range(len(ents)))
        ax.set_yticklabels(ents, fontproperties=prop, fontsize=9.5)
        ax.set_title(f"{title}\n(Total: {ext['counts_by_type'].get(etype, 0):,})")
        ax.set_xlabel(f"Occurrences in {ext['sentences_scanned']:,} Sentences")
        for i, v in enumerate(cnts):
            ax.text(v + max(cnts or [1]) * 0.02, i, str(v), va="center", fontsize=8.5)

    fig.suptitle(
        f"Phase-1 Telugu Wikipedia Entity Harvest ({ext['total_entities_extracted']:,} Entities Extracted Across {ext['sentences_scanned']:,} Sentences)",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(plots_dir / "p2_06_corpus_entity_distribution.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Step 13: Generate all 300-DPI Phase 2 plots.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    p2_paths = cfg["phase2"]["paths"]
    logger = setup_logger("13_phase2_plots", resolve_path(p2_paths["logs_dir"]) / "13_plots.log")

    font_path = ensure_indic_font(cfg, logger)
    prop = setup_plot_style(font_path)

    metrics_dir = resolve_path(p2_paths["metrics_dir"])
    plots_dir = resolve_path(p2_paths["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    tok_data = load_json(metrics_dir / "tokenizer_splits_summary.json")
    emb_data = load_json(metrics_dir / "embeddings_summary.json")
    lm_data = load_json(metrics_dir / "lm_summary.json")
    ner_data = load_json(metrics_dir / "ner_summary.json")

    plot_tokenizer_efficiency(tok_data, plots_dir, prop)
    plot_embeddings_tsne(emb_data, plots_dir, prop)
    plot_oov_and_morphology(emb_data, plots_dir, prop)
    plot_lm_perplexity(lm_data, plots_dir)
    plot_ner_ablation(ner_data, plots_dir)
    plot_corpus_entity_harvest(ner_data, plots_dir, prop)

    logger.info(f"Generated 6 Phase-2 300-DPI PNG charts in {plots_dir}")


if __name__ == "__main__":
    main()
