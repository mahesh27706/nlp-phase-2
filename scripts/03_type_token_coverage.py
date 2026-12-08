"""Step 3: Reusable Type-Token Ratio & Vocabulary Coverage Engine (Raw & Clean)."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

import regex
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (
    build_script_char_class,
    ensure_dirs,
    load_config,
    resolve_path,
    save_json,
    setup_logger,
)

COVERAGE_THRESHOLDS = [10, 25, 50, 75, 90, 95, 99]


def build_indic_word_regex(cfg: dict) -> regex.Pattern:
    """Compile an Indic-aware word regex preserving combining marks and internal ZWJ/ZWNJ."""
    exclude_nums = bool(cfg["cleaning"].get("exclude_numbers_from_lexical_metrics", True))
    script_chars = build_script_char_class(cfg, include_digits=not exclude_nums)
    # Match sequences of target script letters/matras joined optionally by internal ZWJ/ZWNJ
    return regex.compile(rf"[{script_chars}]+(?:[\u200C\u200D][{script_chars}]+)*")


def tokenize_line(line: str, mode: str, indic_word_re: regex.Pattern | None = None) -> list[str]:
    """Tokenize a single line in 'raw' (naive whitespace) or 'clean' (Indic-aware) mode."""
    if mode == "raw":
        return line.split()
    if mode == "clean":
        assert indic_word_re is not None
        return [tok.strip("\u200C\u200D") for tok in indic_word_re.findall(line) if tok.strip("\u200C\u200D")]
    raise ValueError(f"Unsupported tokenization mode: {mode}")


def analyze_corpus(
    input_path: Path,
    mode: str,
    output_prefix: str,
    cfg: dict,
    logger=None,
) -> dict:
    """Stream input_path, compute lexical statistics & coverage tables, and save JSON + CSV."""
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    indic_word_re = build_indic_word_regex(cfg) if mode == "clean" else None
    freq_counter: Counter[str] = Counter()
    total_lines = 0
    total_tokens = 0

    total_bytes = input_path.stat().st_size if input_path.exists() else 0
    with input_path.open("r", encoding="utf-8", errors="replace") as f:
        pbar = tqdm(total=total_bytes, unit="B", unit_scale=True, desc=f"TTC ({output_prefix})")
        for line in f:
            pbar.update(len(line.encode("utf-8")))
            total_lines += 1
            tokens = tokenize_line(line, mode, indic_word_re)
            if tokens:
                freq_counter.update(tokens)
                total_tokens += len(tokens)
        pbar.close()

    vocab_size = len(freq_counter)
    ttr = (vocab_size / total_tokens) if total_tokens else 0.0
    root_ttr = (vocab_size / math.sqrt(total_tokens)) if total_tokens else 0.0

    hapax_count = sum(1 for c in freq_counter.values() if c == 1)
    dis_count = sum(1 for c in freq_counter.values() if c == 2)
    hapax_pct_vocab = (hapax_count / vocab_size * 100.0) if vocab_size else 0.0
    dis_pct_vocab = (dis_count / vocab_size * 100.0) if vocab_size else 0.0

    sorted_items = freq_counter.most_common()

    csv_path = metrics_dir / f"{output_prefix}_type_frequencies.csv"
    coverage_results: dict[str, dict] = {}
    pending_thresholds = list(COVERAGE_THRESHOLDS)
    cum_tokens = 0

    with csv_path.open("w", encoding="utf-8", newline="") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(["rank", "word", "frequency", "relative_pct", "cumulative_pct"])

        for rank, (word, freq) in enumerate(sorted_items, start=1):
            cum_tokens += freq
            rel_pct = (freq / total_tokens * 100.0) if total_tokens else 0.0
            cum_pct = (cum_tokens / total_tokens * 100.0) if total_tokens else 0.0
            writer.writerow([rank, word, freq, f"{rel_pct:.6f}", f"{cum_pct:.6f}"])

            while pending_thresholds and cum_pct >= pending_thresholds[0]:
                th = pending_thresholds.pop(0)
                coverage_results[str(th)] = {
                    "target_coverage_pct": th,
                    "types_required": rank,
                    "vocab_pct": round((rank / vocab_size * 100.0) if vocab_size else 0.0, 4),
                    "actual_coverage_pct": round(cum_pct, 4),
                }

    top_words = [
        {
            "rank": idx,
            "word": word,
            "frequency": freq,
            "relative_pct": round((freq / total_tokens * 100.0) if total_tokens else 0.0, 4),
        }
        for idx, (word, freq) in enumerate(sorted_items[:50], start=1)
    ]

    metrics = {
        "mode": mode,
        "output_prefix": output_prefix,
        "input_path": str(input_path),
        "total_lines": total_lines,
        "total_tokens_N": total_tokens,
        "vocab_size_V": vocab_size,
        "ttr": round(ttr, 6),
        "root_ttr": round(root_ttr, 4),
        "hapax_legomena": {
            "count": hapax_count,
            "pct_of_vocab": round(hapax_pct_vocab, 4),
        },
        "dis_legomena": {
            "count": dis_count,
            "pct_of_vocab": round(dis_pct_vocab, 4),
        },
        "coverage_thresholds": coverage_results,
        "top_50_words": top_words,
        "frequency_csv": str(csv_path),
    }

    json_path = metrics_dir / f"{output_prefix}_metrics.json"
    save_json(metrics, json_path)
    if logger:
        logger.info(
            f"[{output_prefix.upper()}] N={total_tokens:,} tokens | V={vocab_size:,} types | "
            f"TTR={ttr:.5f} | Root-TTR={root_ttr:.2f} | Hapax={hapax_pct_vocab:.2f}%"
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Type-Token & Vocabulary Coverage metrics.")
    parser.add_argument("--input", type=str, default=None, help="Input text file path.")
    parser.add_argument("--mode", choices=["raw", "clean"], default="raw", help="Tokenization mode.")
    parser.add_argument("--output-prefix", type=str, default=None, help="Output file prefix (raw or clean).")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    prefix = args.output_prefix or args.mode
    default_input = (
        cfg["paths"]["standardized_corpus"] if args.mode == "raw" else cfg["paths"]["cleaned_corpus"]
    )
    input_path = resolve_path(args.input or default_input)
    logger = setup_logger(
        f"03_ttc_{prefix}",
        resolve_path(cfg["paths"]["logs_dir"]) / f"ttc_{prefix}.log",
    )
    analyze_corpus(input_path, args.mode, prefix, cfg, logger)


if __name__ == "__main__":
    main()
