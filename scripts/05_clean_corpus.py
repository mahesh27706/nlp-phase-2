"""Step 5: Iterative Indic Cleaning, Unicode Normalization & Raw-vs-Clean Comparison."""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib.util
import re
import sys
import unicodedata
from pathlib import Path

import regex
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (
    ensure_dirs,
    is_target_indic_letter,
    load_config,
    load_json,
    resolve_path,
    save_json,
    setup_logger,
    strip_invisible_controls,
)

# Load Step 3 reusable engine dynamically (filename starts with digit)
_spec = importlib.util.spec_from_file_location(
    "ttc_engine", PROJECT_ROOT / "scripts" / "03_type_token_coverage.py"
)
_ttc_mod = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_ttc_mod)

HTML_TAG_RE = re.compile(r"<[^>]{1,200}>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
CITATION_BRACKET_RE = re.compile(r"\[\s*(?:\d+|citation needed|edit|ఉల్లేఖన అవసరం)\s*\]", re.IGNORECASE)
WIKI_BRACES_RE = re.compile(r"\{\{[^{}]*\}\}")
MARKDOWN_RE = re.compile(r"(?:\*\*|__|~~|```|##+)")
EMOJI_RE = regex.compile(r"[\p{Emoji_Presentation}\p{Extended_Pictographic}]")
LETTER_RE = regex.compile(r"\p{L}")
MULTISPACE_RE = re.compile(r"[ \t]+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
REPEATED_BANG_RE = re.compile(r"!{2,}")
REPEATED_Q_RE = re.compile(r"\?{2,}")
REPEATED_DOTS_RE = re.compile(r"\.{4,}")


def clean_zwj_zwnj_boundaries(text: str, cfg: dict) -> str:
    """Keep ZWJ/ZWNJ only when inside valid Indic script words; strip stray boundary occurrences."""
    if "\u200C" not in text and "\u200D" not in text:
        return text
    out_chars: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch in ("\u200C", "\u200D"):
            left_ok = i > 0 and is_target_indic_letter(text[i - 1], cfg)
            right_ok = i + 1 < n and is_target_indic_letter(text[i + 1], cfg)
            if left_ok and right_ok:
                out_chars.append(ch)
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def normalize_punctuation(text: str) -> str:
    """Normalize quotes, dashes, repeated punctuation, and spacing while keeping sentence markers."""
    replacements = {
        "\u201C": '"',
        "\u201D": '"',
        "\u201E": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00A0": " ",
    }
    for src, dst in replacements.items():
        if src in text:
            text = text.replace(src, dst)

    text = REPEATED_BANG_RE.sub("!", text)
    text = REPEATED_Q_RE.sub("?", text)
    text = REPEATED_DOTS_RE.sub("...", text)
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def compute_indic_alpha_ratio(text: str, cfg: dict) -> tuple[float, int, int]:
    """Return (ratio, indic_alpha_count, total_alpha_count) for a line."""
    indic_alpha = 0
    total_alpha = 0
    for ch in text:
        if LETTER_RE.match(ch):
            total_alpha += 1
            if is_target_indic_letter(ch, cfg):
                indic_alpha += 1
    ratio = (indic_alpha / total_alpha) if total_alpha > 0 else 0.0
    return ratio, indic_alpha, total_alpha


def clean_paragraph(line: str, cfg: dict) -> tuple[str | None, str]:
    """
    Clean a single paragraph and return (cleaned_line_or_None, drop_reason).
    drop_reason is '' if kept, otherwise one of 'empty_after_strip', 'low_indic_ratio'.
    """
    min_ratio = float(cfg["cleaning"].get("min_indic_alpha_ratio", 0.80))
    min_alpha = int(cfg["cleaning"].get("min_alpha_chars_for_line", 3))

    # 1. Unicode NFC normalization & control/invisible cleanup
    text = unicodedata.normalize("NFC", line)
    text = strip_invisible_controls(text)
    text = clean_zwj_zwnj_boundaries(text, cfg)

    # 2. Markup, HTML entities, URLs, emails, citations, emojis
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = CITATION_BRACKET_RE.sub(" ", text)
    text = WIKI_BRACES_RE.sub(" ", text)
    text = MARKDOWN_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)

    # 3. Punctuation & whitespace normalization
    text = normalize_punctuation(text)
    if not text:
        return None, "empty_after_strip"

    # 4. Script-ratio filter
    ratio, _, total_alpha = compute_indic_alpha_ratio(text, cfg)
    if total_alpha < min_alpha or ratio < min_ratio:
        return None, "low_indic_ratio"

    return text, ""


def run_cleaning_pipeline(cfg: dict, logger) -> dict:
    """Stream standardized corpus through iterative cleaning stages and compare raw vs clean metrics."""
    in_path = resolve_path(cfg["paths"]["standardized_corpus"])
    out_path = resolve_path(cfg["paths"]["cleaned_corpus"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dedup = bool(cfg["cleaning"].get("deduplicate_paragraphs", True))

    stats = {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "initial_lines": 0,
        "initial_bytes": in_path.stat().st_size,
        "dropped_empty_after_noise_strip": 0,
        "dropped_low_indic_script_ratio": 0,
        "dropped_exact_duplicates": 0,
        "kept_lines": 0,
        "kept_bytes": 0,
        "nfc_normalized_lines": 0,
    }

    seen_hashes: set[bytes] = set()
    with in_path.open("r", encoding="utf-8", errors="replace") as fin, out_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as fout:
        pbar = tqdm(total=stats["initial_bytes"], unit="B", unit_scale=True, desc="Cleaning Corpus")
        for raw_line in fin:
            pbar.update(len(raw_line.encode("utf-8")))
            stats["initial_lines"] += 1
            raw_stripped = raw_line.rstrip("\r\n")
            if unicodedata.normalize("NFC", raw_stripped) != raw_stripped:
                stats["nfc_normalized_lines"] += 1

            cleaned, reason = clean_paragraph(raw_stripped, cfg)
            if cleaned is None:
                if reason == "empty_after_strip":
                    stats["dropped_empty_after_noise_strip"] += 1
                else:
                    stats["dropped_low_indic_script_ratio"] += 1
                continue

            if dedup:
                digest = hashlib.blake2b(cleaned.encode("utf-8"), digest_size=16).digest()
                if digest in seen_hashes:
                    stats["dropped_exact_duplicates"] += 1
                    continue
                seen_hashes.add(digest)

            out_line = cleaned + "\n"
            fout.write(out_line)
            stats["kept_lines"] += 1
            stats["kept_bytes"] += len(out_line.encode("utf-8"))
        pbar.close()

    stats["retention_lines_pct"] = round(
        (stats["kept_lines"] / stats["initial_lines"] * 100.0) if stats["initial_lines"] else 0.0, 2
    )
    stats["retention_bytes_pct"] = round(
        (stats["kept_bytes"] / stats["initial_bytes"] * 100.0) if stats["initial_bytes"] else 0.0, 2
    )

    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    save_json(stats, metrics_dir / "cleaning_stats.json")
    logger.info(
        f"Cleaning complete: kept {stats['kept_lines']:,}/{stats['initial_lines']:,} lines "
        f"({stats['retention_lines_pct']}%), dropped low-Indic={stats['dropped_low_indic_script_ratio']:,}, "
        f"dups={stats['dropped_exact_duplicates']:,}"
    )

    # Re-run Step 3 on cleaned corpus
    clean_metrics = _ttc_mod.analyze_corpus(out_path, mode="clean", output_prefix="clean", cfg=cfg, logger=logger)

    raw_metrics_path = metrics_dir / "raw_metrics.json"
    if raw_metrics_path.exists():
        raw_metrics = load_json(raw_metrics_path)
        comparison = build_comparison(raw_metrics, clean_metrics, stats)
        save_json(comparison, metrics_dir / "raw_vs_clean_comparison.json")
        logger.info(
            f"Raw vs Clean delta: Tokens {raw_metrics['total_tokens_N']:,} -> {clean_metrics['total_tokens_N']:,} | "
            f"Types {raw_metrics['vocab_size_V']:,} -> {clean_metrics['vocab_size_V']:,}"
        )

    return stats


def build_comparison(raw_m: dict, clean_m: dict, clean_stats: dict) -> dict:
    """Create side-by-side raw vs clean delta metrics."""
    def pct_delta(old: float, new: float) -> float:
        return round(((new - old) / old * 100.0) if old else 0.0, 2)

    cov_comp = {}
    for th in ["10", "25", "50", "75", "90", "95", "99"]:
        r_cov = raw_m["coverage_thresholds"].get(th, {})
        c_cov = clean_m["coverage_thresholds"].get(th, {})
        cov_comp[th] = {
            "raw_types": r_cov.get("types_required", 0),
            "raw_vocab_pct": r_cov.get("vocab_pct", 0.0),
            "clean_types": c_cov.get("types_required", 0),
            "clean_vocab_pct": c_cov.get("vocab_pct", 0.0),
            "types_delta_pct": pct_delta(r_cov.get("types_required", 0), c_cov.get("types_required", 0)),
        }

    return {
        "lines": {
            "raw": raw_m["total_lines"],
            "clean": clean_m["total_lines"],
            "delta": clean_m["total_lines"] - raw_m["total_lines"],
            "delta_pct": pct_delta(raw_m["total_lines"], clean_m["total_lines"]),
        },
        "total_tokens_N": {
            "raw": raw_m["total_tokens_N"],
            "clean": clean_m["total_tokens_N"],
            "delta": clean_m["total_tokens_N"] - raw_m["total_tokens_N"],
            "delta_pct": pct_delta(raw_m["total_tokens_N"], clean_m["total_tokens_N"]),
        },
        "vocab_size_V": {
            "raw": raw_m["vocab_size_V"],
            "clean": clean_m["vocab_size_V"],
            "delta": clean_m["vocab_size_V"] - raw_m["vocab_size_V"],
            "delta_pct": pct_delta(raw_m["vocab_size_V"], clean_m["vocab_size_V"]),
        },
        "ttr": {
            "raw": raw_m["ttr"],
            "clean": clean_m["ttr"],
            "delta": round(clean_m["ttr"] - raw_m["ttr"], 6),
        },
        "root_ttr": {
            "raw": raw_m["root_ttr"],
            "clean": clean_m["root_ttr"],
            "delta": round(clean_m["root_ttr"] - raw_m["root_ttr"], 4),
        },
        "hapax_pct_vocab": {
            "raw": raw_m["hapax_legomena"]["pct_of_vocab"],
            "clean": clean_m["hapax_legomena"]["pct_of_vocab"],
            "delta_pp": round(
                clean_m["hapax_legomena"]["pct_of_vocab"] - raw_m["hapax_legomena"]["pct_of_vocab"], 4
            ),
        },
        "coverage_comparison": cov_comp,
        "cleaning_funnel": clean_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean & normalize Indic corpus and recompute metrics.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    logger = setup_logger("05_clean_corpus", resolve_path(cfg["paths"]["logs_dir"]) / "clean_corpus.log")
    run_cleaning_pipeline(cfg, logger)


if __name__ == "__main__":
    main()
