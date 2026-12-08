"""Phase 2 — Step 09: Deterministic Train/Val/Test Splits & Telugu Subword Tokenizers."""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

import regex
import sentencepiece as spm
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, load_config, resolve_path, save_json, setup_logger


def create_splits(cfg: dict, logger) -> dict[str, int]:
    """Create reproducible 90/5/5 train/val/test splits from the Phase-1 clean sentence corpus."""
    corpus_path = resolve_path(cfg["paths"]["final_corpus"])
    splits_dir = resolve_path(cfg["phase2"]["paths"]["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_path = splits_dir / "train.txt"
    val_path = splits_dir / "val.txt"
    test_path = splits_dir / "test.txt"

    seed = int(cfg["phase2"]["seed"])
    min_toks = int(cfg["phase2"]["splits"]["min_tokens_per_sentence"])
    train_ratio = float(cfg["phase2"]["splits"]["train_ratio"])
    val_ratio = float(cfg["phase2"]["splits"]["val_ratio"])

    logger.info(f"Reading Phase-1 clean corpus from {corpus_path} ...")
    lines: list[str] = []
    skipped_short = 0
    with corpus_path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            if len(s.split()) < min_toks:
                skipped_short += 1
                continue
            lines.append(s)

    rng = random.Random(seed)
    rng.shuffle(lines)

    n_total = len(lines)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    train_lines = lines[:n_train]
    val_lines = lines[n_train : n_train + n_val]
    test_lines = lines[n_train + n_val :]

    for path, subset in [(train_path, train_lines), (val_path, val_lines), (test_path, test_lines)]:
        with path.open("w", encoding="utf-8", newline="\n") as out:
            for line in subset:
                out.write(line + "\n")

    stats = {
        "source_sentences": n_total + skipped_short,
        "skipped_short_sentences": skipped_short,
        "retained_sentences": n_total,
        "train_sentences": len(train_lines),
        "val_sentences": len(val_lines),
        "test_sentences": len(test_lines),
    }
    logger.info(
        f"Created splits -> train={stats['train_sentences']:,}, "
        f"val={stats['val_sentences']:,}, test={stats['test_sentences']:,} "
        f"(skipped <{min_toks} tokens: {skipped_short:,})"
    )
    return stats


def train_sentencepiece_unigram(train_path: Path, model_prefix: Path, vocab_size: int, coverage: float, logger) -> Path:
    """Train a SentencePiece Unigram model on the Telugu training split."""
    t0 = time.perf_counter()
    logger.info(f"Training SentencePiece Unigram (vocab={vocab_size}, coverage={coverage}) ...")
    spm.SentencePieceTrainer.Train(
        input=str(train_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=coverage,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        input_sentence_size=300000,
        shuffle_input_sentence=True,
        num_threads=8,
        minloglevel=1,
    )
    model_file = Path(str(model_prefix) + ".model")
    logger.info(f"Saved SentencePiece model to {model_file} in {time.perf_counter() - t0:.1f}s")
    return model_file


def train_bpe_tokenizer(train_path: Path, out_json: Path, vocab_size: int, logger) -> Path:
    """Train a HuggingFace BPE subword tokenizer on the Telugu training split."""
    t0 = time.perf_counter()
    logger.info(f"Training HuggingFace BPE tokenizer (vocab={vocab_size}) ...")
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
    )
    tokenizer.train(files=[str(train_path)], trainer=trainer)
    tokenizer.save(str(out_json))
    logger.info(f"Saved BPE tokenizer to {out_json} in {time.perf_counter() - t0:.1f}s")
    return out_json


def evaluate_tokenizers(
    train_path: Path,
    test_path: Path,
    spm_model_path: Path,
    bpe_json_path: Path,
    vocab_size: int,
    logger,
) -> dict:
    """Compare Whitespace, Akshara, BPE, and SentencePiece Unigram on the held-out test split."""
    logger.info("Building train-split word & akshara vocabularies for tokenizer benchmark ...")
    word_counts: Counter[str] = Counter()
    akshara_vocab: set[str] = set()
    with train_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            word_counts.update(s.split())
            if idx < 100000:
                akshara_vocab.update(regex.findall(r"\X", s))

    # Closed word vocabulary matching the 16k budget vs. full train word vocabulary
    top_words_16k = {w for w, _ in word_counts.most_common(vocab_size - 4)}
    full_train_words = set(word_counts.keys())

    test_lines = [ln.strip() for ln in test_path.open("r", encoding="utf-8") if ln.strip()]
    sp = spm.SentencePieceProcessor(model_file=str(spm_model_path))
    bpe = Tokenizer.from_file(str(bpe_json_path))

    total_chars = sum(len(s) for s in test_lines)
    total_words = sum(len(s.split()) for s in test_lines)

    # 1. Word-level (closed 16k) & Word-level (full train vocab)
    word16k_oov = 0
    wordfull_oov = 0
    for s in test_lines:
        for w in s.split():
            if w not in top_words_16k:
                word16k_oov += 1
            if w not in full_train_words:
                wordfull_oov += 1

    # 2. Akshara / Grapheme clusters
    akshara_tokens = 0
    akshara_oov = 0
    for s in test_lines:
        clusters = regex.findall(r"\X", s)
        akshara_tokens += len(clusters)
        for c in clusters:
            if c not in akshara_vocab:
                akshara_oov += 1

    # 3. HuggingFace BPE (16k)
    bpe_tokens = 0
    bpe_oov = 0
    bpe_unk_id = bpe.token_to_id("<unk>")
    for s in test_lines:
        enc = bpe.encode(s)
        bpe_tokens += len(enc.ids)
        bpe_oov += sum(1 for tid in enc.ids if tid == bpe_unk_id)

    # 4. SentencePiece Unigram (16k)
    spm_tokens = 0
    spm_oov = 0
    spm_rt_exact = 0
    rt_sample = test_lines[:1000]
    for idx, s in enumerate(test_lines):
        ids = sp.encode(s, out_type=int)
        spm_tokens += len(ids)
        spm_oov += sum(1 for tid in ids if tid == 1)
        if idx < len(rt_sample) and sp.decode(ids) == s:
            spm_rt_exact += 1

    bpe_rt_exact = 0
    for s in rt_sample:
        # Note: Whitespace pre-tokenizer joins with spaces
        decoded = bpe.decode(bpe.encode(s).ids)
        if decoded == s:
            bpe_rt_exact += 1

    n_test = len(test_lines)
    benchmark = {
        "test_sentences": n_test,
        "test_total_words": total_words,
        "test_total_chars": total_chars,
        "models": [
            {
                "name": f"Word (Top-{vocab_size // 1000}k Closed)",
                "vocab_size": vocab_size,
                "test_tokens": total_words,
                "avg_tokens_per_sentence": round(total_words / n_test, 2),
                "fertility_tokens_per_word": 1.0,
                "oov_tokens": word16k_oov,
                "oov_rate_pct": round(100.0 * word16k_oov / total_words, 3),
                "chars_per_token": round(total_chars / total_words, 2),
                "roundtrip_exact_pct": round(100.0 * (1.0 - word16k_oov / total_words), 2),
            },
            {
                "name": "Word (Full Train Vocab)",
                "vocab_size": len(full_train_words),
                "test_tokens": total_words,
                "avg_tokens_per_sentence": round(total_words / n_test, 2),
                "fertility_tokens_per_word": 1.0,
                "oov_tokens": wordfull_oov,
                "oov_rate_pct": round(100.0 * wordfull_oov / total_words, 3),
                "chars_per_token": round(total_chars / total_words, 2),
                "roundtrip_exact_pct": round(100.0 * (1.0 - wordfull_oov / total_words), 2),
            },
            {
                "name": "Akshara / Grapheme (\\X)",
                "vocab_size": len(akshara_vocab),
                "test_tokens": akshara_tokens,
                "avg_tokens_per_sentence": round(akshara_tokens / n_test, 2),
                "fertility_tokens_per_word": round(akshara_tokens / total_words, 2),
                "oov_tokens": akshara_oov,
                "oov_rate_pct": round(100.0 * akshara_oov / akshara_tokens, 3),
                "chars_per_token": round(total_chars / akshara_tokens, 2),
                "roundtrip_exact_pct": 100.0,
            },
            {
                "name": f"Custom Telugu BPE ({vocab_size // 1000}k)",
                "vocab_size": bpe.get_vocab_size(),
                "test_tokens": bpe_tokens,
                "avg_tokens_per_sentence": round(bpe_tokens / n_test, 2),
                "fertility_tokens_per_word": round(bpe_tokens / total_words, 2),
                "oov_tokens": bpe_oov,
                "oov_rate_pct": round(100.0 * bpe_oov / bpe_tokens, 4),
                "chars_per_token": round(total_chars / bpe_tokens, 2),
                "roundtrip_exact_pct": round(100.0 * bpe_rt_exact / len(rt_sample), 2),
            },
            {
                "name": f"SentencePiece Unigram ({vocab_size // 1000}k)",
                "vocab_size": sp.get_piece_size(),
                "test_tokens": spm_tokens,
                "avg_tokens_per_sentence": round(spm_tokens / n_test, 2),
                "fertility_tokens_per_word": round(spm_tokens / total_words, 2),
                "oov_tokens": spm_oov,
                "oov_rate_pct": round(100.0 * spm_oov / spm_tokens, 4),
                "chars_per_token": round(total_chars / spm_tokens, 2),
                "roundtrip_exact_pct": round(100.0 * spm_rt_exact / len(rt_sample), 2),
            },
        ],
    }

    probe_words = [
        "విద్యార్థులకు",
        "అభివృద్ధికి",
        "తెలంగాణలో",
        "పరిశోధనలు",
        "గ్రామాలలోని",
        "రాజ్యాంగంలోని",
        "భారతదేశంలో",
        "విశ్వవిద్యాలయం",
    ]
    examples = []
    for w in probe_words:
        examples.append({
            "word": w,
            "aksharas": regex.findall(r"\X", w),
            "spm_pieces": sp.encode(w, out_type=str),
            "bpe_pieces": bpe.encode(w).tokens,
            "in_full_word_vocab": w in full_train_words,
            "in_16k_word_vocab": w in top_words_16k,
        })
    benchmark["morphological_examples"] = examples
    return benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Step 09: Splits & Subword Tokenizers.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    p2_paths = cfg["phase2"]["paths"]
    logger = setup_logger("09_phase2_tokenizer_splits", resolve_path(p2_paths["logs_dir"]) / "09_tokenizer_splits.log")

    split_stats = create_splits(cfg, logger)

    splits_dir = resolve_path(p2_paths["splits_dir"])
    models_dir = resolve_path(p2_paths["models_dir"])
    tok_cfg = cfg["phase2"]["tokenizer"]

    spm_prefix = models_dir / "spm_te_unigram"
    bpe_json = models_dir / "bpe_te_16k.json"

    spm_model_path = train_sentencepiece_unigram(
        splits_dir / "train.txt",
        spm_prefix,
        int(tok_cfg["vocab_size"]),
        float(tok_cfg["character_coverage"]),
        logger,
    )
    train_bpe_tokenizer(splits_dir / "train.txt", bpe_json, int(tok_cfg["vocab_size"]), logger)

    benchmark = evaluate_tokenizers(
        splits_dir / "train.txt",
        splits_dir / "test.txt",
        spm_model_path,
        bpe_json,
        int(tok_cfg["vocab_size"]),
        logger,
    )

    summary = {
        "splits": split_stats,
        "tokenizer_benchmark": benchmark,
        "artifacts": {
            "spm_model": str(spm_model_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "bpe_json": str(bpe_json.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
    }
    out_path = resolve_path(p2_paths["metrics_dir"]) / "tokenizer_splits_summary.json"
    save_json(summary, out_path)
    logger.info(f"Saved tokenizer & split benchmark to {out_path}")


if __name__ == "__main__":
    main()
