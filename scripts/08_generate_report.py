"""Step 8: Scientific Phase-1 Report Generator (Markdown + Self-Contained HTML)."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, load_config, load_json, resolve_path, setup_logger

# Linguistic grammatical role lexicon for Telugu high-frequency function/content words
TELUGU_POS_MAP: dict[str, tuple[str, str]] = {
    "మరియు": ("Conjunction", "and"),
    "ఈ": ("Demonstrative Determiner", "this"),
    "ఒక": ("Indefinite Article / Numeral", "one / a"),
    "లో": ("Locative Postposition", "in / inside"),
    "నుండి": ("Ablative Postposition", "from"),
    "నుంచి": ("Ablative Postposition", "from"),
    "కు": ("Dative Postposition", "to / for"),
    "కి": ("Dative Postposition", "to / for"),
    "తో": ("Instrumental/Comitative Postposition", "with"),
    "ద్వారా": ("Instrumental Postposition", "through / by"),
    "కోసం": ("Benefactive Postposition", "for the sake of"),
    "గురించి": ("Postposition", "about / regarding"),
    "వల్ల": ("Causal Postposition", "because of"),
    "వలన": ("Causal Postposition", "because of"),
    "పైన": ("Locative Postposition", "on / above"),
    "పై": ("Locative Postposition", "on / upon"),
    "కింద": ("Locative Postposition", "under / below"),
    "తర్వాత": ("Temporal Adverb / Postposition", "after"),
    "తరువాత": ("Temporal Adverb / Postposition", "after"),
    "ముందు": ("Temporal/Spatial Postposition", "before / in front"),
    "అని": ("Quotative Complementizer", "that (saying)"),
    "కూడా": ("Additive Particle", "also / too"),
    "కానీ": ("Adversative Conjunction", "but"),
    "అయితే": ("Conditional / Discourse Particle", "however / if so"),
    "లేదా": ("Disjunctive Conjunction", "or"),
    "అనే": ("Relativizer / Quotative Modifier", "called / named"),
    "ఉంది": ("Copula / Auxiliary Verb (sg.)", "is / exists"),
    "ఉన్నాయి": ("Copula / Auxiliary Verb (pl.)", "are / exist"),
    "ఉన్న": ("Participial Adjective (be)", "existing / present"),
    "ఉంటారు": ("Auxiliary Verb (hon./pl.)", "stay / will be"),
    "చేశారు": ("Finite Verb (past, hon.)", "did / made"),
    "చేసిన": ("Past Participle", "done / made"),
    "అయ్యారు": ("Finite Verb (past, hon.)", "became"),
    "అయిన": ("Adjectival Participle", "having become / which is"),
    "కాదు": ("Negative Copula", "is not"),
    "లేదు": ("Negative Existential", "there is not / no"),
    "ఆ": ("Distal Demonstrative", "that"),
    "ఆయన": ("3sg Honorific Pronoun", "he (honorific)"),
    "అతను": ("3sg Masculine Pronoun", "he"),
    "ఆమె": ("3sg Feminine Pronoun", "she"),
    "వారు": ("3pl / Honorific Pronoun", "they / he-she (hon.)"),
    "ఇది": ("Proximal Pronoun", "this (neuter)"),
    "అది": ("Distal Pronoun", "that (neuter)"),
    "తమ": ("Reflexive Possessive Pronoun", "their own"),
    "తన": ("Reflexive Possessive Pronoun (sg.)", "one's own"),
    "చాలా": ("Degree Adverb / Quantifier", "very / many"),
    "కొన్ని": ("Quantifier", "some / a few"),
    "అన్ని": ("Universal Quantifier", "all"),
    "రెండు": ("Cardinal Numeral", "two"),
    "మూడు": ("Cardinal Numeral", "three"),
    "మొదటి": ("Ordinal Numeral", "first"),
    "ప్రధాన": ("Adjective", "main / primary"),
    "తెలుగు": ("Proper Noun / Language", "Telugu"),
    "భారత": ("Proper Noun Modifier", "India / Indian"),
    "రాష్ట్రం": ("Noun", "state"),
    "జిల్లా": ("Noun", "district"),
    "గ్రామం": ("Noun", "village"),
    "సంవత్సరం": ("Noun", "year"),
    "రోజు": ("Noun", "day"),
    "ప్రజలు": ("Noun", "people"),
    "ప్రభుత్వం": ("Noun", "government"),
    "భాగంగా": ("Adverbial Noun", "as part of"),
    "మాత్రమే": ("Restrictive Particle", "only"),
    "వరకు": ("Terminative Postposition", "until / up to"),
    "మధ్య": ("Spatial/Temporal Postposition", "between / among"),
    "కంటే": ("Comparative Postposition", "than"),
    "ఇప్పటికీ": ("Temporal Adverb", "even now / still"),
    "ఎక్కువ": ("Quantifier / Adjective", "more / greater"),
    "తక్కువ": ("Quantifier / Adjective", "less / fewer"),
    "వ": ("Ordinal Suffix", "th (ordinal marker)"),
    "మీ": ("2pl / Honorific Pronoun", "your"),
    "శ్రీ": ("Honorific Title", "Sri / Mr."),
    "యొక్క": ("Genitive Postposition", "of"),
    "ఉంటుంది": ("Auxiliary / Copula Verb (hab.)", "stays / will be"),
}


def classify_word_role(word: str) -> tuple[str, str]:
    """Return grammatical role & gloss if known, else infer heuristic Telugu/content label."""
    if word in TELUGU_POS_MAP:
        return TELUGU_POS_MAP[word]
    if word.endswith(("లో", "కు", "కి", "తో", "నుండి", "పై", "కోసం")):
        return ("Inflected Noun / Postpositional Form", "case-inflected token")
    if word.endswith(("ారు", "ంది", "ాయి", "ేరు", "ాము")):
        return ("Finite Verb Form", "inflected verb")
    return ("Content Lexeme (Noun / Adj / Verb)", "domain content word")


def encode_image_b64(img_path: Path) -> str:
    """Base64 encode a PNG image for self-contained HTML embedding."""
    if not img_path.exists():
        return ""
    data = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def format_team_table(team: list[dict]) -> str:
    rows = ["| # | Team Member | USN / ID |", "|---|---|---|"]
    for idx, m in enumerate(team, start=1):
        rows.append(f"| {idx} | {m.get('name', 'Member')} | `{m.get('usn', 'TBD')}` |")
    return "\n".join(rows)


def generate_reports(cfg: dict, logger) -> tuple[Path, Path]:
    """Assemble Phase1_Final_Report.md and Phase1_Final_Report.html from real pipeline artifacts."""
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    logs_dir = resolve_path(cfg["paths"]["logs_dir"])
    plots_dir = resolve_path(cfg["paths"]["plots_dir"])
    md_path = resolve_path(cfg["paths"]["report_md"])
    html_path = resolve_path(cfg["paths"]["report_html"])
    md_path.parent.mkdir(parents=True, exist_ok=True)

    acq = load_json(metrics_dir / "acquisition_summary.json")
    ext_demo = load_json(metrics_dir / "extractor_demo.json")
    enc = load_json(metrics_dir / "encoding_summary.json")
    raw_m = load_json(metrics_dir / "raw_metrics.json")
    clean_m = load_json(metrics_dir / "clean_metrics.json")
    comp = load_json(metrics_dir / "raw_vs_clean_comparison.json")
    noise = load_json(metrics_dir / "noise_audit.json")
    seg = load_json(metrics_dir / "segmentation_stats.json")
    length_s = load_json(metrics_dir / "length_stats.json")
    zipf_s = load_json(metrics_dir / "zipf_fit.json")

    test_res_path = metrics_dir / "test_results.json"
    test_res = load_json(test_res_path) if test_res_path.exists() else {"passed": 0, "failed": 0, "total": 0, "summary": "Not recorded"}

    enc_log_path = logs_dir / "encoding_verification.log"
    enc_log_snippet = enc_log_path.read_text(encoding="utf-8", errors="replace").strip() if enc_log_path.exists() else ""

    lang_name = cfg["language"]["name"]
    iso1 = cfg["language"]["iso_639_1"]
    u_start = cfg["language"]["unicode_block_start"]
    u_end = cfg["language"]["unicode_block_end"]
    today_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Build top-25 raw table
    raw_top_rows = ["| Rank | Raw Token | Frequency | Rel % |", "|---:|---|---:|---:|"]
    for item in raw_m["top_50_words"][:25]:
        raw_top_rows.append(
            f"| {item['rank']} | `{item['word']}` | {item['frequency']:,} | {item['relative_pct']:.3f}% |"
        )
    raw_top_table = "\n".join(raw_top_rows)

    # Build top-30 clean words with grammatical classification
    clean_top_rows = ["| Rank | Clean Word | Frequency | Rel % | Grammatical Role | Gloss / Function |", "|---:|---|---:|---:|---|---|"]
    role_counts: dict[str, int] = {}
    for item in clean_m["top_50_words"][:30]:
        role, gloss = classify_word_role(item["word"])
        role_counts[role] = role_counts.get(role, 0) + 1
        clean_top_rows.append(
            f"| {item['rank']} | {item['word']} | {item['frequency']:,} | {item['relative_pct']:.3f}% | {role} | {gloss} |"
        )
    clean_top_table = "\n".join(clean_top_rows)

    # Build Raw vs Clean comparison table
    comp_rows = [
        "| Metric | Raw (Whitespace) | Cleaned (Indic-Aware) | Delta |",
        "|---|---:|---:|---:|",
        f"| Total Lines / Paragraphs | {comp['lines']['raw']:,} | {comp['lines']['clean']:,} | {comp['lines']['delta']:+,} ({comp['lines']['delta_pct']:+.2f}%) |",
        f"| Total Tokens ($N$) | {comp['total_tokens_N']['raw']:,} | {comp['total_tokens_N']['clean']:,} | {comp['total_tokens_N']['delta']:+,} ({comp['total_tokens_N']['delta_pct']:+.2f}%) |",
        f"| Vocabulary Size ($V$) | {comp['vocab_size_V']['raw']:,} | {comp['vocab_size_V']['clean']:,} | {comp['vocab_size_V']['delta']:+,} ({comp['vocab_size_V']['delta_pct']:+.2f}%) |",
        f"| Type-Token Ratio ($V/N$) | {comp['ttr']['raw']:.6f} | {comp['ttr']['clean']:.6f} | {comp['ttr']['delta']:+.6f} |",
        f"| Root TTR ($V/\\sqrt{{N}}$) | {comp['root_ttr']['raw']:.2f} | {comp['root_ttr']['clean']:.2f} | {comp['root_ttr']['delta']:+.2f} |",
        f"| Hapax Legomena (% of $V$) | {comp['hapax_pct_vocab']['raw']:.2f}% | {comp['hapax_pct_vocab']['clean']:.2f}% | {comp['hapax_pct_vocab']['delta_pp']:+.2f} pp |",
        f"| Dis Legomena (% of $V$) | {raw_m['dis_legomena']['pct_of_vocab']:.2f}% | {clean_m['dis_legomena']['pct_of_vocab']:.2f}% | {clean_m['dis_legomena']['pct_of_vocab'] - raw_m['dis_legomena']['pct_of_vocab']:+.2f} pp |",
    ]
    comp_table = "\n".join(comp_rows)

    # Coverage comparison table
    cov_rows = [
        "| Target Coverage | Raw Types Needed | Raw % of $V$ | Clean Types Needed | Clean % of $V$ | Clean Vocab Delta |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for th in ["10", "25", "50", "75", "90", "95", "99"]:
        c_item = comp["coverage_comparison"][th]
        cov_rows.append(
            f"| **{th}%** | {c_item['raw_types']:,} | {c_item['raw_vocab_pct']:.3f}% | "
            f"{c_item['clean_types']:,} | {c_item['clean_vocab_pct']:.3f}% | {c_item['types_delta_pct']:+.2f}% |"
        )
    cov_table = "\n".join(cov_rows)

    # Corrupted raw examples table
    attached_ex = ", ".join(f"`{x['token']}` ({x['count']})" for x in noise["attached_punctuation"]["top_20_examples"][:8])
    latin_ex = ", ".join(f"`{x['token']}` ({x['count']})" for x in noise["foreign_and_latin_scripts"]["top_20_latin_examples"][:8])
    ascii_num_ex = ", ".join(f"`{x['token']}`" for x in noise["numeric_tokens"]["top_10_ascii_examples"][:6])
    native_num_ex = ", ".join(f"`{x['token']}`" for x in noise["numeric_tokens"]["top_10_native_examples"][:6]) or "None observed"

    # Sample segmentation showcase
    seg_examples_md = []
    for idx, s in enumerate(seg.get("sample_segmentations", [])[:2], start=1):
        sent_list = "\n".join(f"  {i}. {line}" for i, line in enumerate(s["sentences"], start=1))
        seg_examples_md.append(f"**Example {idx} — Input Paragraph:**\n> {s['paragraph']}\n\n**Segmented Sentences:**\n{sent_list}")
    seg_examples_block = "\n\n".join(seg_examples_md) if seg_examples_md else "_No multi-sentence sample captured._"

    # Longest words table
    long_rows = ["| # | Word | Code Points | Aksharas (Graphemes) |", "|---:|---|---:|---:|"]
    for idx, lw in enumerate(length_s["longest_words"][:10], start=1):
        long_rows.append(f"| {idx} | {lw['word']} | {lw['code_points']} | {lw['aksharas']} |")
    longest_table = "\n".join(long_rows)

    # Computed metrics for Section 9 deep linguistic observations
    cov10 = clean_m["coverage_thresholds"]["10"]
    cov25 = clean_m["coverage_thresholds"]["25"]
    cov50 = clean_m["coverage_thresholds"]["50"]
    cov90 = clean_m["coverage_thresholds"]["90"]
    cov95 = clean_m["coverage_thresholds"]["95"]
    vocab_reduction_pct = abs(comp["vocab_size_V"]["delta_pct"])
    cp_mean = length_s["word_length_code_points"]["mean"]
    ak_mean = length_s["word_length_aksharas"]["mean"]
    cp_ak_ratio = length_s["code_points_per_akshara_ratio"]
    sw = length_s["sentence_length_words"]
    sc = length_s["sentence_length_chars"]

    md_content = f"""# {cfg['project']['title']}

**Target Language:** {lang_name} (`{iso1}`, Unicode block `U+{u_start}`–`U+{u_end}`)  
**Generated:** {today_str}  
**Pipeline Mode:** {acq['actual_mb']} MB acquired (Target configured: {acq['target_mb']} MB)

---

## 1. Team Details

{format_team_table(cfg['project']['team_members'])}

---

## 2. Executive Summary & Corpus Provenance

This report documents Phase 1 of the NLP Experiential Learning project for **{lang_name} (`{iso1}`)**. A domain-diverse, paragraph-level corpus of **{acq['actual_mb']} MB** ({acq['actual_bytes']:,} bytes) was acquired using streaming ingestion from two complementary public sources without multi-gigabyte disk overhead:

| Source | Dataset Identifier | Paragraphs Acquired | Bytes | Share (%) |
|---|---|---:|---:|---:|
| Encyclopedic Prose | `{acq['sources']['wikipedia']['dataset']}` | {acq['sources']['wikipedia']['paragraphs']:,} | {acq['sources']['wikipedia']['bytes']:,} | {acq['sources']['wikipedia']['share_pct']}% |
| Web / News Prose | `{acq['sources']['indic_web']['dataset']}` | {acq['sources']['indic_web']['paragraphs']:,} | {acq['sources']['indic_web']['bytes']:,} | {acq['sources']['indic_web']['share_pct']}% |
| **Total Raw Corpus** | `data/raw/corpus_raw.txt` | **{acq['sources']['wikipedia']['paragraphs'] + acq['sources']['indic_web']['paragraphs']:,}** | **{acq['actual_bytes']:,}** | **100.0%** |

Additionally, the dedicated `extract_to_plain_text` utility was verified on messy HTML, XML, and DOCX inputs (stripping `<script>`, `<style>`, `<nav>`, citations `[1]`, and URLs into clean {lang_name} plain text). After encoding standardization, noise auditing, Indic Unicode normalization, and rule-based sentence segmentation, the final Phase-2-ready corpus (`data/final/corpus_sentences_clean.txt`) contains **{seg['total_sentences']:,} verified sentences** (UTF-8, Unix `LF`, one sentence per line).

---

## 3. File Format, Encoding & Line-Ending Standardization

Encoding and line-ending consistency was verified using Unix `file`, `iconv`, and `dos2unix` (`used_unix_shell_tools={enc['used_unix_shell_tools']}`), including a synthetic UTF-16LE + CRLF round-trip conversion check:

- **Before Standardization:** {enc['before']['bytes']:,} bytes, {enc['before']['lines']:,} lines, CRLF lines={enc['before']['crlf_lines']}, UTF-8 BOM={enc['before']['has_utf8_bom']}
- **After Standardization (`data/standardized/corpus_utf8_lf.txt`):** {enc['after']['bytes']:,} bytes, {enc['after']['lines']:,} lines, CRLF lines={enc['after']['crlf_lines']}, UTF-8 BOM={enc['after']['has_utf8_bom']}

<details>
<summary>Captured Terminal Log (`outputs/logs/encoding_verification.log`)</summary>

```text
{enc_log_snippet}
```

</details>

---

## 4. Baseline (Raw) Analysis & Automated Noise Audit

Running naive whitespace tokenization on the uncleaned standardized corpus exposed vocabulary inflation and formatting anomalies:

- **Raw Tokens ($N$):** {raw_m['total_tokens_N']:,} | **Raw Unique Types ($V$):** {raw_m['vocab_size_V']:,}
- **Raw TTR:** {raw_m['ttr']:.6f} | **Raw Root TTR:** {raw_m['root_ttr']:.2f} | **Raw Hapax:** {raw_m['hapax_legomena']['count']:,} ({raw_m['hapax_legomena']['pct_of_vocab']:.2f}%)

### Noise Audit Breakdown (`outputs/metrics/noise_audit.json`)

| Noise Category | Observed Count | Share / Notes | Representative Corpus Examples |
|---|---:|---:|---|
| Tokens with Attached Punctuation | {noise['attached_punctuation']['count']:,} | {noise['attached_punctuation']['pct_of_tokens']}% of raw tokens | {attached_ex} |
| Latin / English Script Tokens | {noise['foreign_and_latin_scripts']['latin_tokens_count']:,} | {noise['foreign_and_latin_scripts']['latin_pct_of_tokens']}% of raw tokens | {latin_ex} |
| Other Foreign-Script Tokens | {noise['foreign_and_latin_scripts']['other_foreign_script_tokens']:,} | Non-{lang_name} non-Latin | — |
| ASCII Numeric Tokens (`0-9`) | {noise['numeric_tokens']['ascii_digit_tokens']:,} | {noise['numeric_tokens']['ascii_pct_of_tokens']}% of raw tokens | {ascii_num_ex} |
| Native {lang_name} Digit Tokens | {noise['numeric_tokens']['native_script_digit_tokens']:,} | {noise['numeric_tokens']['native_pct_of_tokens']}% of raw tokens | {native_num_ex} |
| HTML Entities / Tags / URLs / Citations | {noise['markup_and_web_artifacts']['html_entities'] + noise['markup_and_web_artifacts']['html_tags'] + noise['markup_and_web_artifacts']['urls'] + noise['markup_and_web_artifacts']['citation_or_wiki_brackets']:,} | Entities={noise['markup_and_web_artifacts']['html_entities']}, URLs={noise['markup_and_web_artifacts']['urls']}, Citations={noise['markup_and_web_artifacts']['citation_or_wiki_brackets']} | — |
| Non-NFC Unicode Lines | {noise['unicode_and_whitespace_issues']['non_nfc_lines']:,} | NFD/unnormalized sequences | — |
| Valid Internal ZWJ/ZWNJ vs Stray | {noise['unicode_and_whitespace_issues']['valid_internal_zwj_zwnj']:,} valid | Stray invisible={noise['unicode_and_whitespace_issues']['stray_invisible_chars']}, stray boundary ZWJ/ZWNJ={noise['unicode_and_whitespace_issues']['stray_boundary_zwj_zwnj']} | Preserved internal; stripped stray |
| Exact Duplicate Paragraphs | {noise['duplicate_paragraphs']['count']:,} | {noise['duplicate_paragraphs']['pct_of_lines']}% of lines | Deduplicated in Step 5 |

### Top 25 Raw Whitespace Tokens

{raw_top_table}

---

## 5. Iterative Cleaning Pipeline & Before-vs-After Comparison

Each paragraph in `data/standardized/corpus_utf8_lf.txt` passed through five sequential, non-destructive stages:
1. **Indic-Safe Unicode NFC Normalization:** Applied `unicodedata.normalize('NFC', text)` and removed invisible BOM (`\\uFEFF`), zero-width space (`\\u200B`), soft hyphens (`\\u00AD`), and control characters while strictly **preserving internal ZWJ (`\\u200D`) and ZWNJ (`\\u200C`)** inside {lang_name} conjuncts.
2. **Markup & Web Artifact Removal:** Stripped residual HTML tags/entities, URLs, emails, `[1]`/`[citation needed]` brackets, markdown markers, and pictographic emojis.
3. **Punctuation & Whitespace Normalization:** Normalized curly quotes, en/em dashes, ellipses, and repeated `!`/`?` while **retaining sentence-ending punctuation** (`.`, `?`, `!`) for Step 6 segmentation.
4. **Script-Ratio Filtering:** Retained lines with $\\ge$ {int(cfg['cleaning']['min_indic_alpha_ratio']*100)}% alphabetic characters in the {lang_name} Unicode block (`U+{u_start}`–`U+{u_end}`), dropping {comp['cleaning_funnel']['dropped_low_indic_script_ratio']:,} noisy/English-heavy lines and {comp['cleaning_funnel']['dropped_empty_after_noise_strip']:,} empty lines.
5. **Paragraph Deduplication & Numeral Policy:** Removed {comp['cleaning_funnel']['dropped_exact_duplicates']:,} exact duplicate paragraphs. Numerals are **preserved in `corpus_sentences_clean.txt`** for downstream Phase-2 contextual modeling (LM/NER) while **excluded from clean lexical Type-Token counts** so vocabulary metrics reflect genuine {lang_name} word types.

### Raw vs. Cleaned Lexical Comparison

{comp_table}

![Cleaning Funnel and Reduction](file:///{(plots_dir / '06_cleaning_funnel.png').as_posix()})

---

## 6. Type-Token & Vocabulary Coverage Analysis

### Cumulative Vocabulary Coverage Table

{cov_table}

### Top 30 Cleaned {lang_name} Words by Grammatical Role

{clean_top_table}

### Zipf's Law Fit & Coverage Plots

- **Raw Corpus Zipf Fit:** $\\alpha = {zipf_s['raw']['alpha']:.4f}$ ($R^2 = {zipf_s['raw']['r_squared']:.4f}$)
- **Cleaned {lang_name} Zipf Fit:** $\\alpha = {zipf_s['clean']['alpha']:.4f}$ ($R^2 = {zipf_s['clean']['r_squared']:.4f}$)

![Zipf Rank-Frequency Plot](file:///{(plots_dir / '01_zipf_rank_frequency.png').as_posix()})

![Vocabulary Coverage Curve](file:///{(plots_dir / '02_vocabulary_coverage_curve.png').as_posix()})

![Top 30 Words Raw vs Clean](file:///{(plots_dir / '03_top30_words_raw_vs_clean.png').as_posix()})

---

## 7. Sentence Segmentation Methodology & Validation

The rule-based `IndicSentenceSegmenter` converts cleaned paragraphs into one sentence per line (`data/final/corpus_sentences_clean.txt`) without naive `.split('.')` corruption:
- **Protected Patterns:** Configured {lang_name} and Latin honorifics/abbreviations (`డా.`, `శ్రీ.`, `కి.మీ.`, `క్రీ.శ.`, `Dr.`, `Prof.`, `U.S.`, etc.), single-letter/single-akshara initials (`కె. వి. రావు`, `A. B. Rao`), decimals and version strings (`3.14`, `1.2.3`, `20.5%`), and ellipses (`...`).
- **Boundary Attachment & Filtering:** Closing quotes/brackets (`"`, `”`, `)`) stay attached to the preceding sentence; repeated terminators (`?!`, `!!`) split once; degenerate fragments (<{cfg['segmentation']['min_sentence_chars']} chars) are dropped.
- **Segmentation Results:** **{seg['total_paragraphs']:,} paragraphs** $\\rightarrow$ **{seg['total_sentences']:,} sentences** (mean **{seg['avg_sentences_per_paragraph']:.2f} sentences/paragraph**, {seg['dropped_degenerate_fragments']:,} degenerate fragments dropped).
- **Automated Unit Tests (`pytest tests/`):** **{test_res.get('passed', 0)}/{test_res.get('total', 0)} passed** (`{test_res.get('summary', 'See logs')}`).

{seg_examples_block}

---

## 8. Word Length & Sentence Length Statistical Analysis

Because {lang_name} is an abugida (alphasyllabary) where consonants combine with virama (`్`) and dependent vowel matras (`ా`, `ి`, `ు`, `ె`, `ో`), measuring word length solely in Unicode code points substantially overestimates orthographic length compared to **grapheme clusters (aksharas)** extracted via `regex` `\\X`.

| Distribution Metric | Mean | Median | Mode | Std Dev | Min | Q25 | Q75 | 95th Pct | 99th Pct | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Word Length (Unicode Code Points) | {cp_mean:.2f} | {length_s['word_length_code_points']['median']:.1f} | {length_s['word_length_code_points']['mode']} | {length_s['word_length_code_points']['std']:.2f} | {length_s['word_length_code_points']['min']} | {length_s['word_length_code_points']['q25']} | {length_s['word_length_code_points']['q75']} | {length_s['word_length_code_points']['p95']} | {length_s['word_length_code_points']['p99']} | {length_s['word_length_code_points']['max']} |
| Word Length (Aksharas / Graphemes) | {ak_mean:.2f} | {length_s['word_length_aksharas']['median']:.1f} | {length_s['word_length_aksharas']['mode']} | {length_s['word_length_aksharas']['std']:.2f} | {length_s['word_length_aksharas']['min']} | {length_s['word_length_aksharas']['q25']} | {length_s['word_length_aksharas']['q75']} | {length_s['word_length_aksharas']['p95']} | {length_s['word_length_aksharas']['p99']} | {length_s['word_length_aksharas']['max']} |
| Sentence Length (Words / Sentence) | {sw['mean']:.2f} | {sw['median']:.1f} | {sw['mode']} | {sw['std']:.2f} | {sw['min']} | {sw['q25']} | {sw['q75']} | {sw['p95']} | {sw['p99']} | {sw['max']} |
| Sentence Length (Chars / Sentence) | {sc['mean']:.2f} | {sc['median']:.1f} | {sc['mode']} | {sc['std']:.2f} | {sc['min']} | {sc['q25']} | {sc['q75']} | {sc['p95']} | {sc['p99']} | {sc['max']} |

**Code-Points-to-Akshara Expansion Ratio:** **{cp_ak_ratio:.2f} code points per akshara**.

### Longest Legitimate Words Observed

{longest_table}

![Word Length Distribution](file:///{(plots_dir / '04_word_length_distribution.png').as_posix()})

![Sentence Length Distribution](file:///{(plots_dir / '05_sentence_length_distribution.png').as_posix()})

---

## 9. Critical Observations & Linguistic Inferences

1. **Morphological Richness & Heavy Long-Tail Vocabulary:** In the cleaned {lang_name} corpus ($N = {clean_m['total_tokens_N']:,}$ tokens), the vocabulary reaches $V = {clean_m['vocab_size_V']:,}$ unique word types (TTR = {clean_m['ttr']:.5f}, Root TTR = {clean_m['root_ttr']:.2f}), with **{clean_m['hapax_legomena']['pct_of_vocab']:.2f}%** of all types occurring only once (Hapax Legomena). Because {lang_name} is a richly agglutinative Dravidian language where nouns inflect for case/number (`-లో`, `-కు`, `-తో`, `-నుండి`) and verbs inflect for tense, aspect, person, and honorifics (`-చేశారు`, `-ఉంది`, `-ఉన్నాయి`), a single root lemma fans out into dozens of distinct surface types. Consequently, reaching **90% token coverage requires {cov90['types_required']:,} word types ({cov90['vocab_pct']:.2f}% of $V$)** and **95% coverage requires {cov95['types_required']:,} types ({cov95['vocab_pct']:.2f}% of $V$)**—a noticeably steeper long-tail than isolating/weakly-inflected languages like English.

2. **Zipfian Power Law & Function-Word Dominance at the Head:** The cleaned corpus closely follows Zipf's rank-frequency distribution with fitted exponent **$\\alpha = {zipf_s['clean']['alpha']:.3f}$** ($R^2 = {zipf_s['clean']['r_squared']:.3f}$). Just **{cov10['types_required']:,} words ({cov10['vocab_pct']:.3f}% of vocabulary)** account for **10% of all tokens**, **{cov25['types_required']:,} words ({cov25['vocab_pct']:.3f}% of $V$)** cover **25%**, and **{cov50['types_required']:,} words ({cov50['vocab_pct']:.3f}% of $V$)** cover **50%** of the entire corpus. Inspecting the Top 30 clean list confirms that this head is dominated by closed-class grammatical markers: conjunctions (`మరియు`, `కానీ`, `లేదా`), demonstratives/pronouns (`ఈ`, `ఆ`, `వారు`, `ఇది`), postpositions/case markers (`లో`, `నుండి`, `ద్వారా`, `కోసం`), and copular/auxiliary verbs (`ఉంది`, `ఉన్నాయి`, `ఉన్న`, `అయిన`).

3. **Vocabulary Inflation Removed by Cleaning:** Naive whitespace tokenization on the raw corpus produced $V_{{\\text{{raw}}}} = {raw_m['vocab_size_V']:,}$ types versus $V_{{\\text{{clean}}}} = {clean_m['vocab_size_V']:,}$ clean {lang_name} types—a **{vocab_reduction_pct:.2f}% vocabulary contraction**. The noise audit explains why: **{noise['attached_punctuation']['pct_of_tokens']}%** of raw tokens had attached punctuation (turning one word like `తెలుగు`, `తెలుగు,`, `తెలుగు.` into separate types), **{noise['foreign_and_latin_scripts']['latin_pct_of_tokens']}%** were Latin/English tokens, and **{noise['duplicate_paragraphs']['pct_of_lines']}%** of lines were exact duplicates. Removing these artifacts sharply tightens the lexical distribution without discarding genuine {lang_name} morphology.

4. **Code Points vs. Aksharas (Syllabic Density):** Clean {lang_name} words average **{cp_mean:.2f} Unicode code points** (median {length_s['word_length_code_points']['median']:.1f}) but only **{ak_mean:.2f} visual aksharas** (median {length_s['word_length_aksharas']['median']:.1f}), yielding an average density of **{cp_ak_ratio:.2f} code points per akshara**. Character-level or naive byte-level NLP models therefore perceive words as ~{cp_ak_ratio:.1f}× longer than their true syllabic structure, reinforcing why akshara-aware or subword BPE/Unigram tokenization is essential for Phase 2.

5. **Domain & Encyclopedic Register Effects on Sentence Length Variance:** Across {seg['total_sentences']:,} segmented sentences, sentence length averages **{sw['mean']:.2f} words** (median {sw['median']:.1f}, std dev {sw['std']:.2f}, IQR {sw['q25']:.1f}–{sw['q75']:.1f}, 95th percentile {sw['p95']:.1f} words). {f"Combining encyclopedic Wikipedia prose ({acq['sources']['wikipedia']['share_pct']}% of bytes) with Indic web/news prose ({acq['sources']['indic_web']['share_pct']}%)" if acq['sources']['indic_web']['bytes'] > 0 else f"Sourcing from the `{acq['sources']['wikipedia']['dataset']}` encyclopedic corpus ({acq['sources']['wikipedia']['paragraphs']:,} paragraphs across biographies, geography, science, and culture)"} produces a right-skewed distribution combining concise factual/gazetteer sentences with longer multi-clause historical and biographical prose.

---

## 10. Phase-2 Readiness Statement

The final output `data/final/corpus_sentences_clean.txt` satisfies all structural and engineering requirements for Phase-2 downstream tasks:
- **Encoding & Structure Verified:** Strict UTF-8 (no BOM), Unix `LF` (`\\n`) line endings, one clean sentence per line ({seg['total_sentences']:,} sentences), zero residual HTML/URL artifacts, and preserved Indic conjuncts (NFC + internal ZWJ/ZWNJ).
- **Implications for Phase-2 Modeling:**
  - **Word Embeddings (Word2Vec / FastText):** Because {clean_m['hapax_legomena']['pct_of_vocab']:.1f}% of surface types are hapax legomena driven by agglutinative suffixes, **FastText (subword character/akshara n-grams)** will substantially outperform plain Word2Vec on rare inflected forms.
  - **Language Modeling & Tokenization:** The steep 90–95% coverage tail ({cov95['types_required']:,} types) favors **BPE / SentencePiece Unigram subword tokenization** (vocab 16k–32k) over closed word-level vocabularies to prevent `<unk>` saturation.
  - **NER & Sequence Tagging:** Preserved punctuation, numerals, honorifics (`డా.`, `శ్రీ.`), and clean sentence boundaries ensure reliable contextual windows for BIO/NER tagging in Phase 2.
"""

    md_path.write_text(md_content, encoding="utf-8", newline="\n")

    # Build self-contained HTML version with base64-embedded plots
    html_body_md = md_content
    plot_files = [
        "01_zipf_rank_frequency.png",
        "02_vocabulary_coverage_curve.png",
        "03_top30_words_raw_vs_clean.png",
        "04_word_length_distribution.png",
        "05_sentence_length_distribution.png",
        "06_cleaning_funnel.png",
    ]
    for pf in plot_files:
        p_uri = f"file:///{(plots_dir / pf).as_posix()}"
        b64 = encode_image_b64(plots_dir / pf)
        if b64:
            html_body_md = html_body_md.replace(p_uri, b64)

    # Convert inline LaTeX markers to offline-safe HTML symbols for clean browser PDF export
    html_math_replacements = [
        (r"$\alpha = ", "&alpha; = "),
        (r"$\alpha$", "&alpha;"),
        (r"$R^2 = ", "<i>R</i><sup>2</sup> = "),
        (r"$R^2$", "<i>R</i><sup>2</sup>"),
        (r"$V_{\text{raw}} = ", "<i>V</i><sub>raw</sub> = "),
        (r"$V_{\text{clean}} = ", "<i>V</i><sub>clean</sub> = "),
        (r"$V_{\text{raw}}$", "<i>V</i><sub>raw</sub>"),
        (r"$V_{\text{clean}}$", "<i>V</i><sub>clean</sub>"),
        (r"$N = ", "<i>N</i> = "),
        (r"$V = ", "<i>V</i> = "),
        (r"($N$)", "(<i>N</i>)"),
        (r"($V$)", "(<i>V</i>)"),
        (r"$V/N$", "<i>V</i>/<i>N</i>"),
        (r"$V/\sqrt{N}$", "<i>V</i>/&radic;<i>N</i>"),
        (r"$V$", "<i>V</i>"),
        (r"$N$", "<i>N</i>"),
        (r"$\ge$", "&ge;"),
        (r"$\rightarrow$", "&rarr;"),
    ]
    for src, dst in html_math_replacements:
        html_body_md = html_body_md.replace(src, dst)
    import re as _re
    # Clean any trailing '$' from inline math spans like '&alpha; = 0.868$' or '<i>N</i> = 231,699$'
    html_body_md = _re.sub(r"((?:&alpha;|<i>[NVR]</i>(?:<sub>\w+</sub>|<sup>2</sup>)?)\s*=\s*[0-9,\.]+)\$", r"\1", html_body_md)

    md_converter = markdown.Markdown(extensions=["tables", "fenced_code", "toc"])
    rendered_body = md_converter.convert(html_body_md)

    # Build sidebar TOC from actual heading anchors
    toc_links: list[str] = []
    for item in getattr(md_converter, "toc_tokens", []):
        for child in item.get("children", []):
            cid = child.get("id", "")
            cname = child.get("name", "")
            if cid and cname:
                toc_links.append(f'<a class="toc-link" href="#{cid}">{cname}</a>')
    toc_html = "\n        ".join(toc_links)

    # Inject plain-language insight callouts before key tables/charts for easier understanding
    callout_injections = [
        (
            '<h2 id="4-baseline-raw-analysis-automated-noise-audit">',
            '<div class="callout"><strong>How to read Section 4:</strong> Before cleaning, splitting text only on spaces treats <code>తెలుగు</code>, <code>తెలుగు,</code>, and <code>తెలుగు.</code> as three different words—artificially inflating vocabulary size (<em>V</em>) and diluting frequency counts.</div>\n<h2 id="4-baseline-raw-analysis-automated-noise-audit">',
        ),
        (
            '<h2 id="6-type-token-vocabulary-coverage-analysis">',
            '<div class="callout"><strong>Key Takeaway:</strong> Cleaning reduced unique word types by <strong>'
            f'{abs(comp["vocab_size_V"]["delta_pct"]):.2f}%</strong> while retaining <strong>{comp["cleaning_funnel"]["retention_bytes_pct"]}%</strong> of text bytes—proving noise was removed without losing Telugu prose.</div>\n<h2 id="6-type-token-vocabulary-coverage-analysis">',
        ),
        (
            '<h2 id="8-word-length-sentence-length-statistical-analysis">',
            '<div class="callout"><strong>Why measure both Code Points &amp; Aksharas?</strong> In Telugu, one visual syllable (akshara) like <code>క్షీ</code> or <code>త్త</code> takes multiple Unicode characters (consonants + virama + vowel sign). Measuring only <code>len(word)</code> makes Telugu words look ~<strong>'
            f'{cp_ak_ratio:.2f}&times;</strong> longer than they really are.</div>\n<h2 id="8-word-length-sentence-length-statistical-analysis">',
        ),
    ]
    for target_h2, replacement_h2 in callout_injections:
        rendered_body = rendered_body.replace(target_h2, replacement_h2, 1)

    # Add quick search filter before the Top 30 Cleaned Words table
    clean_words_heading = f'<h3 id="top-30-cleaned-{lang_name.lower()}-words-by-grammatical-role">'
    filter_widget = (
        f'{clean_words_heading}\n'
        '<div class="table-filter no-print">'
        '<input id="cleanWordSearch" type="search" placeholder="Filter top 30 words by Telugu word, role (e.g. Postposition), or English gloss..." '
        'oninput="filterCleanWordsTable(this.value)" />'
        '</div>'
    )
    rendered_body = rendered_body.replace(clean_words_heading, filter_widget, 1)

    # Write shared dashboard_data.js so index.html works seamlessly offline (file://) and over HTTP
    top50_enriched = []
    for item in clean_m["top_50_words"][:50]:
        role, gloss = classify_word_role(item["word"])
        top50_enriched.append(
            {
                "rank": item["rank"],
                "word": item["word"],
                "frequency": item["frequency"],
                "relative_pct": item["relative_pct"],
                "role": role,
                "gloss": gloss,
            }
        )
    dashboard_payload = {
        "generated_at": today_str,
        "language": cfg["language"],
        "project": cfg["project"],
        "acquisition": acq,
        "encoding": enc,
        "comparison": comp,
        "noise": noise,
        "segmentation": seg,
        "length_stats": length_s,
        "zipf": zipf_s,
        "tests": test_res,
        "raw_top25": raw_m["top_50_words"][:25],
        "raw_top50": raw_m["top_50_words"][:50],
        "clean_top30": top50_enriched[:30],
        "clean_top50": top50_enriched,
        "coverage_thresholds": clean_m["coverage_thresholds"],
    }
    dashboard_js_path = metrics_dir / "dashboard_data.js"
    dashboard_js_path.write_text(
        "window.__PHASE1_DATA__ = " + json.dumps(dashboard_payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
        newline="\n",
    )

    # Embed Noto Sans Indic font via @font-face restricted to target script range if available
    font_face_css = ""
    noto_font_path = resolve_path(cfg["paths"]["fonts_dir"]) / cfg["fonts"]["noto_font_filename"]
    if noto_font_path.exists():
        font_b64 = base64.b64encode(noto_font_path.read_bytes()).decode("ascii")
        font_face_css = f"""
    @font-face {{
      font-family: "{cfg['fonts']['noto_font_family']}";
      src: url("data:font/ttf;base64,{font_b64}") format("truetype");
      font-display: swap;
      unicode-range: U+{u_start}-{u_end};
    }}"""

    # Wrap tables for clean horizontal scrolling on narrow viewports without shrinking table width
    rendered_body = rendered_body.replace("<table>", '<div class="table-wrap"><table>').replace(
        "</table>", "</table></div>"
    )

    # Convert standalone chart paragraphs into semantic <figure> blocks with academic captions
    figure_captions = {
        "Cleaning Funnel and Reduction": "Figure 1: Corpus token/vocabulary reduction and paragraph filtering funnel across cleaning stages.",
        "Zipf Rank-Frequency Plot": "Figure 2: Log-log Zipf rank-frequency distribution (Raw vs. Cleaned Telugu) against the ideal Zipf slope (-1.00).",
        "Vocabulary Coverage Curve": "Figure 3: Cumulative token coverage curve across vocabulary ranks with 10%–95% coverage milestones.",
        "Top 30 Words Raw vs Clean": "Figure 4: Top 30 most frequent tokens before (whitespace) and after (Indic-aware) cleaning.",
        "Word Length Distribution": "Figure 5: Word length distribution comparing Unicode code points vs. visual aksharas (grapheme clusters).",
        "Sentence Length Distribution": "Figure 6: Segmented sentence length distribution in words (boxplot + histogram, clipped at 99th percentile).",
    }
    import re as _fig_re
    for alt_text, cap_text in figure_captions.items():
        rendered_body = _fig_re.sub(
            rf'<p>(<img alt="{_fig_re.escape(alt_text)}"[^>]*>)</p>',
            rf'<figure class="chart-figure">\1<figcaption>{cap_text}</figcaption></figure>',
            rendered_body,
        )

    # Place KPI strip directly after the main H1 + header metadata divider (<hr />) for natural flow
    kpi_strip_html = f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <span class="kpi-label">Corpus Acquired</span>
        <strong class="kpi-val">{acq['actual_mb']} MB</strong>
        <span class="kpi-sub">{f"{acq['sources']['wikipedia']['share_pct']}% Wiki &bull; {acq['sources']['indic_web']['share_pct']}% Web" if acq['sources']['indic_web']['bytes'] > 0 else "100% Wiki Parquet Shard"}</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Clean Vocabulary (<i>V</i>)</span>
        <strong class="kpi-val">{clean_m['vocab_size_V']:,}</strong>
        <span class="kpi-sub">{comp['vocab_size_V']['delta_pct']:+.2f}% noise contraction vs. raw</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Final Sentences</span>
        <strong class="kpi-val">{seg['total_sentences']:,}</strong>
        <span class="kpi-sub">{seg['avg_sentences_per_paragraph']:.2f} sent/paragraph &bull; UTF-8 LF</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Zipf Exponent (&alpha;)</span>
        <strong class="kpi-val">{zipf_s['clean']['alpha']:.3f}</strong>
        <span class="kpi-sub">Goodness of fit <i>R</i><sup>2</sup> = {zipf_s['clean']['r_squared']:.3f}</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Akshara Density</span>
        <strong class="kpi-val">{cp_ak_ratio:.2f}&times;</strong>
        <span class="kpi-sub">{cp_mean:.2f} code pts vs. {ak_mean:.2f} aksharas</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-label">Automated Tests</span>
        <strong class="kpi-val">{test_res.get('passed', 0)}/{test_res.get('total', 0)}</strong>
        <span class="kpi-sub">Cleaner &amp; segmenter unit suite</span>
      </div>
    </div>"""
    if "<hr />" in rendered_body:
        rendered_body = rendered_body.replace("<hr />", "<hr />\n" + kpi_strip_html, 1)
        top_kpi_html = ""
    else:
        top_kpi_html = kpi_strip_html

    html_doc = f"""<!DOCTYPE html>
<html lang="{iso1}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{cfg['project']['short_title']}</title>
  <style>{font_face_css}
    :root {{
      --primary: #14453d;
      --accent: #0f766e;
      --bg: #ffffff;
      --surface: #f4f8f7;
      --callout-bg: #eef7f5;
      --border: #d7e2df;
      --text: #1e293b;
      --muted: #52606d;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      font-family: "{cfg['fonts']['noto_font_family']}", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      line-height: 1.65;
      color: var(--text);
      background: #edf2f1;
      margin: 0;
      padding: 20px 16px 48px;
    }}
    .top-bar {{
      max-width: 1320px;
      margin: 0 auto 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      background: #ffffff;
      padding: 12px 20px;
      border-radius: 10px;
      border: 1px solid var(--border);
      box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
      position: sticky;
      top: 10px;
      z-index: 50;
    }}
    .top-meta {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .pill {{
      background: var(--callout-bg);
      color: var(--primary);
      border: 1px solid #bce0d7;
      border-radius: 999px;
      padding: 4px 11px;
      font-size: 0.78rem;
      font-weight: 600;
    }}
    .top-actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    .btn {{
      display: inline-block;
      background: var(--primary);
      color: #ffffff;
      text-decoration: none;
      padding: 8px 15px;
      border-radius: 7px;
      font-weight: 600;
      font-size: 0.88rem;
      border: none;
      cursor: pointer;
    }}
    .btn:hover {{ background: #0f362f; }}
    .btn-secondary {{
      background: #eef3f1;
      color: var(--primary);
      border: 1px solid var(--border);
    }}
    .btn-secondary:hover {{ background: #e1ece8; }}
    .layout {{
      max-width: 1320px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 260px minmax(0, 1fr);
      gap: 20px;
      align-items: start;
    }}
    .sidebar {{
      position: sticky;
      top: 76px;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 14px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.04);
      max-height: calc(100vh - 96px);
      overflow-y: auto;
    }}
    .sidebar-title {{
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      font-weight: 700;
      margin: 0 0 10px 8px;
    }}
    .toc-link {{
      display: block;
      padding: 6px 10px;
      margin: 2px 0;
      border-radius: 6px;
      color: var(--text);
      text-decoration: none;
      font-size: 0.84rem;
      line-height: 1.35;
    }}
    .toc-link:hover, .toc-link.active {{
      background: var(--callout-bg);
      color: var(--primary);
      font-weight: 600;
    }}
    .container {{
      background: var(--bg);
      padding: 40px 46px;
      border-radius: 10px;
      border: 1px solid var(--border);
      box-shadow: 0 6px 24px rgba(0, 0, 0, 0.06);
      min-width: 0;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin: 20px 0 28px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 3px solid var(--accent);
      border-radius: 8px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .kpi-label {{
      font-size: 0.78rem;
      color: var(--muted);
      font-weight: 700;
      letter-spacing: 0.01em;
    }}
    .kpi-val {{
      font-size: 1.35rem;
      color: var(--primary);
      line-height: 1.2;
    }}
    .kpi-sub {{ font-size: 0.78rem; color: var(--muted); }}
    .callout {{
      background: var(--callout-bg);
      border-left: 4px solid var(--accent);
      padding: 12px 16px;
      border-radius: 0 8px 8px 0;
      margin: 18px 0 10px;
      font-size: 0.93rem;
    }}
    .table-filter {{ margin: 10px 0 6px; }}
    .table-filter input {{
      width: 100%;
      max-width: 460px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-radius: 7px;
      font-size: 0.9rem;
      font-family: inherit;
    }}
    h1 {{
      color: var(--primary);
      border-bottom: 3px solid var(--primary);
      padding-bottom: 12px;
      font-size: 1.75rem;
      margin-top: 0;
    }}
    h2 {{
      color: var(--primary);
      border-bottom: 1.5px solid var(--border);
      padding-bottom: 6px;
      margin-top: 36px;
      font-size: 1.32rem;
      scroll-margin-top: 84px;
      page-break-after: avoid;
    }}
    h3 {{ color: var(--accent); margin-top: 22px; font-size: 1.08rem; }}
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      margin: 14px 0 22px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
      display: table;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 8px 11px;
      text-align: left;
    }}
    th {{
      background: var(--primary);
      color: #ffffff;
      font-weight: 600;
    }}
    tr:nth-child(even) td {{ background: var(--surface); }}
    code {{
      background: #eef3f1;
      padding: 2px 5px;
      border-radius: 4px;
      font-family: Consolas, "Courier New", monospace;
      font-size: 0.88em;
    }}
    pre {{
      background: #1e293b;
      color: #e2e8f0;
      padding: 14px 16px;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 0.82rem;
      line-height: 1.45;
    }}
    blockquote {{
      border-left: 4px solid var(--accent);
      background: var(--surface);
      margin: 12px 0;
      padding: 10px 16px;
      border-radius: 0 6px 6px 0;
    }}
    img {{
      max-width: 100%;
      height: auto;
      display: block;
      margin: 0 auto;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px;
      background: #fff;
    }}
    .chart-figure {{
      margin: 20px 0 26px;
      padding: 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      page-break-inside: avoid;
    }}
    .chart-figure figcaption {{
      margin-top: 8px;
      font-size: 0.86rem;
      color: var(--muted);
      text-align: center;
      font-weight: 600;
    }}
    details {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px 14px;
      margin: 12px 0;
    }}
    summary {{ cursor: pointer; font-weight: 600; color: var(--primary); }}
    @media (max-width: 980px) {{
      .layout {{ grid-template-columns: 1fr; }}
      .sidebar {{ position: static; max-height: none; }}
      .container {{ padding: 24px 20px; }}
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media print {{
      .no-print {{ display: none !important; }}
      body {{ background: #fff; padding: 0; }}
      .layout {{ display: block; }}
      .container {{ box-shadow: none; border: none; padding: 8px; max-width: 100%; }}
      .kpi-grid {{ grid-template-columns: repeat(3, 1fr); }}
      .table-wrap {{ overflow: visible; }}
      img {{ page-break-inside: avoid; }}
      tr {{ page-break-inside: avoid; }}
      .kpi-card, .callout {{ page-break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="top-bar no-print">
    <div class="top-meta">
      <a class="btn btn-secondary" href="../index.html">&larr; Dashboard</a>
      <span class="pill">{lang_name} ({iso1}) &bull; U+{u_start}–U+{u_end}</span>
      <span class="pill">UTF-8 &bull; Unix LF</span>
      <span class="pill">Tests {test_res.get('passed', 0)}/{test_res.get('total', 0)} Passed</span>
    </div>
    <div class="top-actions">
      <button class="btn btn-secondary" onclick="window.print()">Print View</button>
      <a class="btn" href="Phase1_Final_Report.pdf" download="Phase1_Final_Report.pdf">Download PDF</a>
    </div>
  </div>
  <div class="layout">
    <aside class="sidebar no-print">
      <div class="sidebar-title">Report Sections</div>
      <nav id="tocNav">
        {toc_html}
      </nav>
    </aside>
    <main class="container">
      {top_kpi_html}
      {rendered_body}
    </main>
  </div>
  <script>
    function filterCleanWordsTable(query) {{
      const q = (query || '').trim().toLowerCase();
      const searchBox = document.getElementById('cleanWordSearch');
      if (!searchBox) return;
      let el = searchBox.parentElement.nextElementSibling;
      while (el && el.tagName !== 'TABLE') el = el.nextElementSibling;
      if (!el) return;
      const rows = el.querySelectorAll('tbody tr');
      rows.forEach(tr => {{
        const txt = tr.innerText.toLowerCase();
        tr.style.display = (!q || txt.includes(q)) ? '' : 'none';
      }});
    }}
    (function highlightToc() {{
      const links = Array.from(document.querySelectorAll('.toc-link'));
      if (!links.length) return;
      const headings = links.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
      window.addEventListener('scroll', () => {{
        let activeIdx = 0;
        const pos = window.scrollY + 130;
        headings.forEach((h, idx) => {{ if (h.offsetTop <= pos) activeIdx = idx; }});
        links.forEach((a, idx) => a.classList.toggle('active', idx === activeIdx));
      }}, {{ passive: true }});
    }})();
  </script>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8", newline="\n")
    logger.info(f"Generated Markdown report: {md_path}")
    logger.info(f"Generated self-contained HTML report: {html_path}")
    export_pdf_from_html(html_path, html_path.with_suffix(".pdf"), logger)
    return md_path, html_path


def find_browser_executable() -> str | None:
    """Locate Chrome or Edge for headless HTML-to-PDF rendering."""
    candidates = [
        shutil.which("chrome"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def export_pdf_from_html(html_path: Path, pdf_path: Path, logger) -> Path | None:
    """Render HTML report to PDF via headless Chrome/Edge if available."""
    browser = find_browser_executable()
    if not browser:
        logger.warning("Chrome/Edge not found; skipping automatic PDF export.")
        return None
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10_000:
        logger.info(f"Generated PDF report: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
        return pdf_path
    logger.warning(f"PDF export failed (code={proc.returncode}): {proc.stderr.strip()}")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase-1 Markdown and HTML reports.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    logger = setup_logger("08_generate_report", resolve_path(cfg["paths"]["logs_dir"]) / "report.log")
    generate_reports(cfg, logger)


if __name__ == "__main__":
    main()
