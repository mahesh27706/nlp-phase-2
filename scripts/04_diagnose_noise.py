"""Step 4: Automated Noise Diagnosis & Anomaly Audit on Standardized Raw Corpus."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import regex
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (
    ensure_dirs,
    get_script_bounds,
    is_native_digit,
    is_target_indic_letter,
    load_config,
    resolve_path,
    save_json,
    setup_logger,
)

HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]{2,10});")
HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]{0,80}>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
BRACKET_ARTIFACT_RE = re.compile(r"\[\d+\]|\[citation needed\]|\{\{[^}]*\}\}", re.IGNORECASE)
MARKDOWN_RE = re.compile(r"(?:\*\*|__|##+|```)")
ASCII_LATIN_RE = re.compile(r"[A-Za-z]")
ASCII_DIGIT_RE = re.compile(r"[0-9]")
STRAY_INVISIBLE_RE = re.compile(r"[\u200B\uFEFF\u00AD]")
CONTROL_CHAR_RE = re.compile(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]")
MULTI_WS_RE = re.compile(r"[ \t]{2,}")
PUNCT_OR_SYM_RE = regex.compile(r"[\p{P}\p{S}]")
LETTER_RE = regex.compile(r"\p{L}")


def diagnose_noise(input_path: Path, cfg: dict, logger) -> dict:
    """Scan standardized raw corpus and quantify linguistic, encoding, and formatting noise."""
    b_start, b_end, d_start, d_end = get_script_bounds(cfg)

    total_lines = 0
    total_tokens = 0
    attached_punct_tokens = 0
    latin_tokens = 0
    other_foreign_tokens = 0
    ascii_numeric_tokens = 0
    native_numeric_tokens = 0

    attached_examples: Counter[str] = Counter()
    latin_examples: Counter[str] = Counter()
    foreign_examples: Counter[str] = Counter()
    ascii_num_examples: Counter[str] = Counter()
    native_num_examples: Counter[str] = Counter()

    html_entity_hits = 0
    html_tag_hits = 0
    url_hits = 0
    email_hits = 0
    bracket_hits = 0
    markdown_hits = 0
    artifact_examples: list[str] = []

    nfd_lines = 0
    stray_invisible_chars = 0
    valid_internal_zwj_zwnj = 0
    stray_boundary_zwj_zwnj = 0
    control_char_hits = 0
    duplicate_ws_lines = 0

    seen_hashes: set[bytes] = set()
    duplicate_lines = 0

    total_bytes = input_path.stat().st_size
    with input_path.open("r", encoding="utf-8", errors="replace") as f:
        pbar = tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Noise Audit")
        for raw_line in f:
            pbar.update(len(raw_line.encode("utf-8")))
            line = raw_line.rstrip("\n")
            total_lines += 1

            # Duplicate paragraph/line check
            digest = hashlib.blake2b(line.strip().encode("utf-8"), digest_size=16).digest()
            if digest in seen_hashes:
                duplicate_lines += 1
            else:
                seen_hashes.add(digest)

            # Unicode & whitespace anomalies
            if unicodedata.normalize("NFC", line) != line:
                nfd_lines += 1
            stray_invisible_chars += len(STRAY_INVISIBLE_RE.findall(line))
            control_char_hits += len(CONTROL_CHAR_RE.findall(line))
            if MULTI_WS_RE.search(line):
                duplicate_ws_lines += 1

            # Markup / web artifacts
            for regex_obj, counter_name in [
                (HTML_ENTITY_RE, "entity"),
                (HTML_TAG_RE, "tag"),
                (URL_RE, "url"),
                (EMAIL_RE, "email"),
                (BRACKET_ARTIFACT_RE, "bracket"),
                (MARKDOWN_RE, "markdown"),
            ]:
                matches = regex_obj.findall(line)
                if matches:
                    if counter_name == "entity":
                        html_entity_hits += len(matches)
                    elif counter_name == "tag":
                        html_tag_hits += len(matches)
                    elif counter_name == "url":
                        url_hits += len(matches)
                    elif counter_name == "email":
                        email_hits += len(matches)
                    elif counter_name == "bracket":
                        bracket_hits += len(matches)
                    elif counter_name == "markdown":
                        markdown_hits += len(matches)
                    if len(artifact_examples) < 20:
                        for m in matches[:2]:
                            if len(artifact_examples) < 20:
                                artifact_examples.append(m)

            # Token-level diagnostics
            for tok in line.split():
                total_tokens += 1

                # ZWJ / ZWNJ internal vs stray check
                for idx, ch in enumerate(tok):
                    if ch in ("\u200C", "\u200D"):
                        left_ok = idx > 0 and is_target_indic_letter(tok[idx - 1], cfg)
                        right_ok = idx + 1 < len(tok) and is_target_indic_letter(tok[idx + 1], cfg)
                        if left_ok and right_ok:
                            valid_internal_zwj_zwnj += 1
                        else:
                            stray_boundary_zwj_zwnj += 1

                has_punct = bool(PUNCT_OR_SYM_RE.search(tok))
                has_letter_or_digit = any(c.isalnum() for c in tok) or bool(LETTER_RE.search(tok))
                if has_punct and has_letter_or_digit:
                    attached_punct_tokens += 1
                    if len(attached_examples) < 2000:
                        attached_examples[tok] += 1

                if ASCII_LATIN_RE.search(tok):
                    latin_tokens += 1
                    if len(latin_examples) < 2000:
                        latin_examples[tok] += 1
                else:
                    # Check non-target, non-ASCII letters (other foreign scripts)
                    has_foreign = any(
                        ord(c) > 127
                        and not (b_start <= ord(c) <= b_end)
                        and unicodedata.category(c).startswith("L")
                        for c in tok
                    )
                    if has_foreign:
                        other_foreign_tokens += 1
                        if len(foreign_examples) < 2000:
                            foreign_examples[tok] += 1

                if ASCII_DIGIT_RE.search(tok):
                    ascii_numeric_tokens += 1
                    if len(ascii_num_examples) < 1000:
                        ascii_num_examples[tok] += 1
                if any(is_native_digit(c, cfg) for c in tok):
                    native_numeric_tokens += 1
                    if len(native_num_examples) < 1000:
                        native_num_examples[tok] += 1
        pbar.close()

    audit = {
        "input_path": str(input_path),
        "total_lines": total_lines,
        "total_naive_tokens": total_tokens,
        "attached_punctuation": {
            "count": attached_punct_tokens,
            "pct_of_tokens": round((attached_punct_tokens / total_tokens * 100.0) if total_tokens else 0.0, 4),
            "top_20_examples": [{"token": k, "count": v} for k, v in attached_examples.most_common(20)],
        },
        "foreign_and_latin_scripts": {
            "latin_tokens_count": latin_tokens,
            "latin_pct_of_tokens": round((latin_tokens / total_tokens * 100.0) if total_tokens else 0.0, 4),
            "other_foreign_script_tokens": other_foreign_tokens,
            "top_20_latin_examples": [{"token": k, "count": v} for k, v in latin_examples.most_common(20)],
            "top_20_other_script_examples": [{"token": k, "count": v} for k, v in foreign_examples.most_common(20)],
        },
        "numeric_tokens": {
            "ascii_digit_tokens": ascii_numeric_tokens,
            "ascii_pct_of_tokens": round((ascii_numeric_tokens / total_tokens * 100.0) if total_tokens else 0.0, 4),
            "native_script_digit_tokens": native_numeric_tokens,
            "native_pct_of_tokens": round((native_numeric_tokens / total_tokens * 100.0) if total_tokens else 0.0, 4),
            "top_10_ascii_examples": [{"token": k, "count": v} for k, v in ascii_num_examples.most_common(10)],
            "top_10_native_examples": [{"token": k, "count": v} for k, v in native_num_examples.most_common(10)],
        },
        "markup_and_web_artifacts": {
            "html_entities": html_entity_hits,
            "html_tags": html_tag_hits,
            "urls": url_hits,
            "emails": email_hits,
            "citation_or_wiki_brackets": bracket_hits,
            "markdown_markers": markdown_hits,
            "sample_artifacts": artifact_examples,
        },
        "unicode_and_whitespace_issues": {
            "non_nfc_lines": nfd_lines,
            "stray_invisible_chars": stray_invisible_chars,
            "valid_internal_zwj_zwnj": valid_internal_zwj_zwnj,
            "stray_boundary_zwj_zwnj": stray_boundary_zwj_zwnj,
            "control_chars": control_char_hits,
            "duplicate_whitespace_lines": duplicate_ws_lines,
        },
        "duplicate_paragraphs": {
            "count": duplicate_lines,
            "pct_of_lines": round((duplicate_lines / total_lines * 100.0) if total_lines else 0.0, 4),
        },
    }

    out_path = resolve_path(cfg["paths"]["metrics_dir"]) / "noise_audit.json"
    save_json(audit, out_path)
    logger.info(
        f"Noise audit complete: attached_punct={attached_punct_tokens:,} ({audit['attached_punctuation']['pct_of_tokens']}%), "
        f"latin={latin_tokens:,}, dup_lines={duplicate_lines:,}, non_nfc={nfd_lines:,}"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose raw corpus noise and Unicode anomalies.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    input_path = resolve_path(cfg["paths"]["standardized_corpus"])
    logger = setup_logger("04_diagnose_noise", resolve_path(cfg["paths"]["logs_dir"]) / "noise_audit.log")
    diagnose_noise(input_path, cfg, logger)


if __name__ == "__main__":
    main()
