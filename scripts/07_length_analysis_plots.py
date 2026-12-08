"""Step 7: Word-Length (Code Points vs Aksharas), Sentence-Length & 300-DPI Visualizations."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import regex
import seaborn as sns
from matplotlib import font_manager
from scipy import stats as scipy_stats
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (
    ensure_dirs,
    ensure_indic_font,
    load_config,
    load_json,
    resolve_path,
    save_json,
    setup_logger,
)

# Load Step 3 tokenizer helper
_spec = importlib.util.spec_from_file_location(
    "ttc_engine", PROJECT_ROOT / "scripts" / "03_type_token_coverage.py"
)
_ttc_mod = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_ttc_mod)

GRAPHEME_RE = regex.compile(r"\X")


def configure_matplotlib(cfg: dict, logger) -> font_manager.FontProperties | None:
    """Register Noto Sans Indic font with matplotlib so Indic glyphs render without tofu boxes."""
    sns.set_theme(style="whitegrid", context="paper")
    font_path = ensure_indic_font(cfg, logger)
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    if font_path and font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        prop = font_manager.FontProperties(fname=str(font_path))
        font_family = prop.get_name()
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", font_family, "Arial"]
        logger.info(f"Configured matplotlib fonts: DejaVu Sans (UI) + {font_family} (Indic labels)")
        return prop
    return None


def summarize_distribution(arr: np.ndarray) -> dict:
    """Compute descriptive statistics for a 1D integer array."""
    if arr.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "mode": 0,
            "std": 0.0,
            "min": 0,
            "max": 0,
            "q25": 0.0,
            "q75": 0.0,
            "p95": 0.0,
            "p99": 0.0,
        }
    vals, counts = np.unique(arr, return_counts=True)
    mode_val = int(vals[np.argmax(counts)])
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "mode": mode_val,
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 4),
        "min": int(np.min(arr)),
        "max": int(np.max(arr)),
        "q25": round(float(np.percentile(arr, 25)), 2),
        "q75": round(float(np.percentile(arr, 75)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
    }


def compute_length_distributions(final_corpus_path: Path, cfg: dict, logger) -> tuple[dict, dict]:
    """Compute code-point & akshara word lengths and word/char sentence lengths."""
    indic_word_re = _ttc_mod.build_indic_word_regex(cfg)

    cp_lengths: list[int] = []
    akshara_lengths: list[int] = []
    sent_word_lengths: list[int] = []
    sent_char_lengths: list[int] = []
    unique_word_lengths: dict[str, tuple[int, int]] = {}

    total_bytes = final_corpus_path.stat().st_size
    with final_corpus_path.open("r", encoding="utf-8", errors="replace") as f:
        pbar = tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Length Analysis")
        for line in f:
            pbar.update(len(line.encode("utf-8")))
            sent = line.strip()
            if not sent:
                continue
            words = _ttc_mod.tokenize_line(sent, "clean", indic_word_re)
            # Also count total whitespace-delimited words in sentence for realistic sentence length
            ws_words = sent.split()
            sent_word_lengths.append(len(ws_words))
            sent_char_lengths.append(len(sent))

            for w in words:
                cp_len = len(w)
                ak_len = len(GRAPHEME_RE.findall(w))
                cp_lengths.append(cp_len)
                akshara_lengths.append(ak_len)
                if w not in unique_word_lengths and cp_len <= 60:
                    unique_word_lengths[w] = (cp_len, ak_len)
        pbar.close()

    cp_arr = np.array(cp_lengths, dtype=np.int32)
    ak_arr = np.array(akshara_lengths, dtype=np.int32)
    sw_arr = np.array(sent_word_lengths, dtype=np.int32)
    sc_arr = np.array(sent_char_lengths, dtype=np.int32)

    longest_words = sorted(
        [
            {"word": w, "code_points": cp, "aksharas": ak}
            for w, (cp, ak) in unique_word_lengths.items()
        ],
        key=lambda x: (x["aksharas"], x["code_points"]),
        reverse=True,
    )[:15]

    cp_summary = summarize_distribution(cp_arr)
    ak_summary = summarize_distribution(ak_arr)
    expansion_ratio = round(
        (cp_summary["mean"] / ak_summary["mean"]) if ak_summary["mean"] else 0.0, 4
    )

    stats_dict = {
        "word_length_code_points": cp_summary,
        "word_length_aksharas": ak_summary,
        "code_points_per_akshara_ratio": expansion_ratio,
        "sentence_length_words": summarize_distribution(sw_arr),
        "sentence_length_chars": summarize_distribution(sc_arr),
        "longest_words": longest_words,
    }
    arrays_dict = {
        "cp_arr": cp_arr,
        "ak_arr": ak_arr,
        "sw_arr": sw_arr,
        "sc_arr": sc_arr,
    }
    logger.info(
        f"Word len mean: {cp_summary['mean']:.2f} code points vs {ak_summary['mean']:.2f} aksharas "
        f"(ratio={expansion_ratio:.2f}x) | Sent len mean: {stats_dict['sentence_length_words']['mean']:.2f} words"
    )
    return stats_dict, arrays_dict


def load_freq_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, int]]]:
    """Read rank, frequency, cumulative_pct arrays and top 30 word-freq pairs from CSV."""
    ranks: list[int] = []
    freqs: list[int] = []
    cums: list[float] = []
    top30: list[tuple[str, int]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            r = int(row["rank"])
            fq = int(row["frequency"])
            cum = float(row["cumulative_pct"])
            ranks.append(r)
            freqs.append(fq)
            cums.append(cum)
            if len(top30) < 30:
                top30.append((row["word"], fq))
    return (
        np.array(ranks, dtype=np.int64),
        np.array(freqs, dtype=np.int64),
        np.array(cums, dtype=np.float64),
        top30,
    )


def fit_zipf(ranks: np.ndarray, freqs: np.ndarray) -> dict:
    """Fit log10(freq) = -alpha * log10(rank) + c over ranks >= 1 and <= 50,000."""
    limit = min(len(ranks), 50_000)
    r_sub = ranks[:limit]
    f_sub = freqs[:limit]
    mask = f_sub > 1  # Exclude singletons tail plateau for cleaner Zipf power-law fit
    if np.sum(mask) < 10:
        mask = np.ones_like(f_sub, dtype=bool)
    log_r = np.log10(r_sub[mask])
    log_f = np.log10(f_sub[mask])
    res = scipy_stats.linregress(log_r, log_f)
    alpha = -float(res.slope)
    r2 = float(res.rvalue ** 2)
    return {
        "alpha": round(alpha, 4),
        "r_squared": round(r2, 4),
        "intercept": round(float(res.intercept), 4),
        "fitted_points": int(np.sum(mask)),
    }


def generate_all_plots(
    cfg: dict,
    arrays: dict,
    length_stats: dict,
    logger,
    indic_prop: font_manager.FontProperties | None = None,
) -> dict:
    """Create all 6 publication-quality 300-DPI PNG charts."""
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    plots_dir = resolve_path(cfg["paths"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    lang_name = cfg["language"]["name"]

    raw_ranks, raw_freqs, raw_cums, raw_top30 = load_freq_csv(metrics_dir / "raw_type_frequencies.csv")
    clean_ranks, clean_freqs, clean_cums, clean_top30 = load_freq_csv(metrics_dir / "clean_type_frequencies.csv")
    clean_metrics = load_json(metrics_dir / "clean_metrics.json")
    clean_stats = load_json(metrics_dir / "cleaning_stats.json")
    raw_metrics = load_json(metrics_dir / "raw_metrics.json")
    noise_audit = load_json(metrics_dir / "noise_audit.json")

    zipf_raw = fit_zipf(raw_ranks, raw_freqs)
    zipf_clean = fit_zipf(clean_ranks, clean_freqs)

    # 1. Zipf Rank-Frequency Log-Log Plot
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(raw_ranks, raw_freqs, label=f"Raw Corpus (α={zipf_raw['alpha']:.3f}, R²={zipf_raw['r_squared']:.3f})", alpha=0.75, linewidth=1.8, color="#d95f02")
    ax.loglog(clean_ranks, clean_freqs, label=f"Cleaned {lang_name} (α={zipf_clean['alpha']:.3f}, R²={zipf_clean['r_squared']:.3f})", alpha=0.88, linewidth=2.0, color="#1b9e77")
    # Ideal Zipf (-1 slope anchored at rank=1 clean freq)
    ideal_y = clean_freqs[0] / clean_ranks
    ax.loglog(clean_ranks, ideal_y, "--", color="#333333", alpha=0.75, linewidth=1.4, label="Ideal Zipf Law (slope = -1.00)")
    ax.set_title(f"Zipf's Law Rank-Frequency Distribution — {lang_name} Corpus", fontsize=13, fontweight="bold")
    ax.set_xlabel("Word Rank (log scale)", fontsize=11)
    ax.set_ylabel("Token Frequency (log scale)", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "01_zipf_rank_frequency.png", dpi=300)
    plt.close(fig)

    # 2. Vocabulary Coverage Curve
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.semilogx(raw_ranks, raw_cums, label="Raw Corpus (Whitespace)", color="#d95f02", linewidth=1.9, alpha=0.8)
    ax.semilogx(clean_ranks, clean_cums, label=f"Cleaned {lang_name} (Indic-Aware)", color="#1b9e77", linewidth=2.2)

    for th in ["10", "25", "50", "90", "95"]:
        cov_item = clean_metrics["coverage_thresholds"].get(th)
        if cov_item:
            x_pt = cov_item["types_required"]
            y_pt = cov_item["actual_coverage_pct"]
            ax.scatter([x_pt], [y_pt], color="#7570b3", zorder=5, s=42)
            ax.annotate(
                f"{th}% ({x_pt:,} types)",
                xy=(x_pt, y_pt),
                xytext=(8, -10 if th in ("10", "50") else 6),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#2b2b2b",
            )

    ax.set_title(f"Cumulative Vocabulary Coverage Curve — {lang_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Top Unique Word Types (log scale)", fontsize=11)
    ax.set_ylabel("Cumulative Corpus Token Coverage (%)", fontsize=11)
    ax.set_ylim(0, 103)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_vocabulary_coverage_curve.png", dpi=300)
    plt.close(fig)

    # 3. Top 30 Words Raw vs Clean
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 11))
    r_words = [w for w, _ in raw_top30][::-1]
    r_counts = [c for _, c in raw_top30][::-1]
    c_words = [w for w, _ in clean_top30][::-1]
    c_counts = [c for _, c in clean_top30][::-1]

    ax1.barh(range(len(r_words)), r_counts, color="#e78ac3", edgecolor="#7f3b64", linewidth=0.5)
    ax1.set_yticks(range(len(r_words)))
    ax1.set_yticklabels(r_words, fontsize=9.5)
    if indic_prop is not None:
        for lbl in ax1.get_yticklabels():
            if any(ord(c) > 127 for c in lbl.get_text()):
                lbl.set_fontproperties(indic_prop)
                lbl.set_fontsize(9.5)
    ax1.set_title("Top 30 Tokens — RAW Corpus (Whitespace)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Frequency", fontsize=10)

    ax2.barh(range(len(c_words)), c_counts, color="#66c2a5", edgecolor="#1b6b52", linewidth=0.5)
    ax2.set_yticks(range(len(c_words)))
    ax2.set_yticklabels(c_words, fontsize=9.5)
    if indic_prop is not None:
        for lbl in ax2.get_yticklabels():
            if any(ord(c) > 127 for c in lbl.get_text()):
                lbl.set_fontproperties(indic_prop)
                lbl.set_fontsize(9.5)
    ax2.set_title(f"Top 30 Words — CLEANED {lang_name} Corpus", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Frequency", fontsize=10)

    fig.suptitle(f"Most Frequent Tokens Comparison (Raw vs. Cleaned {lang_name})", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(plots_dir / "03_top30_words_raw_vs_clean.png", dpi=300)
    plt.close(fig)

    # 4. Word Length Distribution: Code Points vs Aksharas
    cp_arr = arrays["cp_arr"]
    ak_arr = arrays["ak_arr"]
    cp_clip = cp_arr[cp_arr <= np.percentile(cp_arr, 99.5)] if cp_arr.size else cp_arr
    ak_clip = ak_arr[ak_arr <= np.percentile(ak_arr, 99.5)] if ak_arr.size else ak_arr

    fig, ax = plt.subplots(figsize=(10, 6))
    max_x = int(max(np.max(cp_clip, initial=10), np.max(ak_clip, initial=10)))
    bins = np.arange(0.5, max_x + 1.5, 1.0)
    ax.hist(cp_clip, bins=bins, density=True, alpha=0.52, color="#fc8d62", edgecolor="#b34d25", label=f"Unicode Code Points (mean={length_stats['word_length_code_points']['mean']:.2f}, med={length_stats['word_length_code_points']['median']:.1f})")
    ax.hist(ak_clip, bins=bins, density=True, alpha=0.60, color="#377eb8", edgecolor="#1d4d75", label=f"Aksharas / Grapheme Clusters (mean={length_stats['word_length_aksharas']['mean']:.2f}, med={length_stats['word_length_aksharas']['median']:.1f})")

    ax.axvline(length_stats["word_length_code_points"]["mean"], color="#b34d25", linestyle="--", linewidth=1.8)
    ax.axvline(length_stats["word_length_aksharas"]["mean"], color="#1d4d75", linestyle="-.", linewidth=1.8)
    ax.set_title(f"Word Length Distribution: Unicode Code Points vs. Aksharas ({lang_name})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Word Length (units per word)", fontsize=11)
    ax.set_ylabel("Probability Density", fontsize=11)
    ax.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "04_word_length_distribution.png", dpi=300)
    plt.close(fig)

    # 5. Sentence Length Distribution (Histogram + Boxplot)
    sw_arr = arrays["sw_arr"]
    p99_sw = length_stats["sentence_length_words"]["p99"]
    sw_clip = sw_arr[sw_arr <= max(p99_sw, 5)] if sw_arr.size else sw_arr

    fig, (ax_box, ax_hist) = plt.subplots(
        2, 1, figsize=(10, 6.8), sharex=True, gridspec_kw={"height_ratios": [0.22, 0.78]}
    )
    sns.boxplot(x=sw_clip, ax=ax_box, color="#8da0cb", fliersize=2)
    ax_box.set_title(
        f"Sentence Length Distribution in Words ({lang_name}, clipped at 99th pct = {p99_sw:.1f})",
        fontsize=12.5,
        fontweight="bold",
    )
    ax_box.set_xlabel("")

    sns.histplot(sw_clip, bins=min(45, max(10, int(np.max(sw_clip, initial=20)))), kde=True, ax=ax_hist, color="#4daf4a", alpha=0.65)
    sw_mean = length_stats["sentence_length_words"]["mean"]
    sw_med = length_stats["sentence_length_words"]["median"]
    ax_hist.axvline(sw_mean, color="#e41a1c", linestyle="--", linewidth=1.8, label=f"Mean = {sw_mean:.2f} words")
    ax_hist.axvline(sw_med, color="#377eb8", linestyle="-.", linewidth=1.8, label=f"Median = {sw_med:.1f} words | Std = {length_stats['sentence_length_words']['std']:.2f}")
    ax_hist.set_xlabel("Words per Sentence", fontsize=11)
    ax_hist.set_ylabel("Sentence Count", fontsize=11)
    ax_hist.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "05_sentence_length_distribution.png", dpi=300)
    plt.close(fig)

    # 6. Cleaning Funnel & Noise Reduction Breakdown
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 5.5))
    stages = ["Raw\n(Whitespace)", "Cleaned\n(Indic-Aware)"]
    tokens_vals = [raw_metrics["total_tokens_N"], clean_metrics["total_tokens_N"]]
    vocab_vals = [raw_metrics["vocab_size_V"], clean_metrics["vocab_size_V"]]
    x = np.arange(len(stages))
    width = 0.36
    b1 = ax_l.bar(x - width / 2, [v / 1e3 for v in tokens_vals], width, label="Total Tokens (×1,000)", color="#386cb0")
    b2 = ax_l.bar(x + width / 2, [v / 1e3 for v in vocab_vals], width, label="Unique Types (×1,000)", color="#fdc086")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(stages, fontsize=10)
    ax_l.set_ylabel("Count (Thousands)", fontsize=10.5)
    ax_l.set_title("Corpus Token & Vocabulary Reduction", fontsize=12, fontweight="bold")
    ax_l.legend(frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_l.annotate(f"{h:,.1f}k", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)

    noise_labels = [
        "Initial Lines",
        "Dropped:\nEmpty/Markup",
        "Dropped:\n<80% Indic",
        "Dropped:\nDuplicates",
        "Final Kept\nParagraphs",
    ]
    noise_vals = [
        clean_stats["initial_lines"],
        clean_stats["dropped_empty_after_noise_strip"],
        clean_stats["dropped_low_indic_script_ratio"],
        clean_stats["dropped_exact_duplicates"],
        clean_stats["kept_lines"],
    ]
    colors = ["#7fc97f", "#beaed4", "#fdc086", "#ffff99", "#386cb0"]
    bars = ax_r.bar(range(len(noise_labels)), noise_vals, color=colors, edgecolor="#333333", linewidth=0.6)
    ax_r.set_xticks(range(len(noise_labels)))
    ax_r.set_xticklabels(noise_labels, fontsize=9)
    ax_r.set_ylabel("Paragraph Count", fontsize=10.5)
    ax_r.set_title("Paragraph Cleaning & Filtering Funnel", fontsize=12, fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax_r.annotate(f"{int(h):,}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)

    fig.suptitle(
        f"Cleaning Impact — Attached Punctuation in Raw: {noise_audit['attached_punctuation']['pct_of_tokens']}% | Latin Tokens: {noise_audit['foreign_and_latin_scripts']['latin_pct_of_tokens']}%",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(plots_dir / "06_cleaning_funnel.png", dpi=300)
    plt.close(fig)

    zipf_summary = {"raw": zipf_raw, "clean": zipf_clean}
    save_json(zipf_summary, metrics_dir / "zipf_fit.json")
    logger.info(f"Generated 6 high-DPI plots in {plots_dir}")
    return zipf_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze word/sentence lengths and generate 300-DPI plots.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    logger = setup_logger(
        "07_length_analysis_plots", resolve_path(cfg["paths"]["logs_dir"]) / "length_plots.log"
    )
    indic_prop = configure_matplotlib(cfg, logger)

    final_path = resolve_path(cfg["paths"]["final_corpus"])
    length_stats, arrays = compute_length_distributions(final_path, cfg, logger)
    save_json(length_stats, resolve_path(cfg["paths"]["metrics_dir"]) / "length_stats.json")
    generate_all_plots(cfg, arrays, length_stats, logger, indic_prop=indic_prop)


if __name__ == "__main__":
    main()
