"""Step 6: Rule-Based Indic Paragraph-to-Sentence Segmenter."""

from __future__ import annotations

import argparse
import re
import sys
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

DOT_PLACEHOLDER = "\uE000DOT\uE000"
ELLIPSIS_PLACEHOLDER = "\uE000ELLIPSIS\uE000"


class IndicSentenceSegmenter:
    """Configurable rule-based sentence segmenter handling Indic punctuation edge cases."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        seg_cfg = cfg["segmentation"]
        self.min_chars = int(seg_cfg.get("min_sentence_chars", 3))
        self.min_alpha = int(seg_cfg.get("min_sentence_alpha_chars", 2))

        terminators = list(cfg["language"].get("sentence_terminators", [".", "?", "!"])) + list(
            cfg["language"].get("secondary_terminators", ["।", "॥"])
        )
        escaped_terms = "".join(re.escape(t) for t in dict.fromkeys(terminators))
        self.split_re = re.compile(
            rf"([{escaped_terms}]+[\"'”’\)\]]*)(?=\s+|$)"
        )

        # Abbreviations from config (both multi-dot like U.S. / కి.మీ. and single-dot like Dr. / డా.)
        abbrevs = sorted(set(seg_cfg.get("abbreviations", [])), key=len, reverse=True)
        escaped_abbrevs = [re.escape(a) for a in abbrevs if a]
        if escaped_abbrevs:
            joined = "|".join(escaped_abbrevs)
            self.abbrev_re = regex.compile(
                rf"(?i)(?<=^|[\s(\[\"'])({joined})\.(?=\s|$|[\"'”’)\],;:])"
            )
        else:
            self.abbrev_re = None

        script_chars = build_script_char_class(cfg, include_digits=False)
        # Single-letter / single-syllable initials (e.g., A. B. Rao or ఎ. బి. రావు)
        self.latin_initial_re = regex.compile(r"(?<=^|[\s(\[\"'])([A-Za-z])\.(?=\s+[A-Za-z])")
        self.indic_initial_re = regex.compile(
            rf"(?<=^|[\s(\[\"'])([{script_chars}]\p{{M}}?)\.(?=\s+[{script_chars}])"
        )
        # Decimals, percentages, version numbers (3.14, 1.2.3, 20.5%)
        self.decimal_re = re.compile(r"(?<=\d)\.(?=\d)")
        # Ellipses (... or …) inside prose
        self.ellipsis_re = re.compile(r"\.{3,}|…")
        # URLs / domains remaining in text
        self.domain_re = re.compile(r"(?<=[A-Za-z0-9])\.(?=[A-Za-z]{2,}\b)")
        self.alpha_re = regex.compile(r"\p{L}")
        self.multispace_re = re.compile(r"\s+")

    def _protect(self, text: str) -> str:
        text = self.decimal_re.sub(DOT_PLACEHOLDER, text)
        text = self.domain_re.sub(DOT_PLACEHOLDER, text)
        # Protect ellipses so '...' never splits into empty fragments
        text = self.ellipsis_re.sub(ELLIPSIS_PLACEHOLDER, text)
        if self.abbrev_re is not None:
            # Handle multi-part abbreviations containing internal dots (e.g., క్రీ.శ., U.S.)
            text = self.abbrev_re.sub(
                lambda m: m.group(1).replace(".", DOT_PLACEHOLDER) + DOT_PLACEHOLDER,
                text,
            )
        text = self.latin_initial_re.sub(rf"\1{DOT_PLACEHOLDER}", text)
        text = self.indic_initial_re.sub(rf"\1{DOT_PLACEHOLDER}", text)
        return text

    def _restore(self, text: str) -> str:
        return text.replace(DOT_PLACEHOLDER, ".").replace(ELLIPSIS_PLACEHOLDER, "...")

    def segment_paragraph(self, paragraph: str) -> tuple[list[str], int]:
        """Segment a single paragraph into clean sentences; returns (sentences, dropped_fragments)."""
        para = self.multispace_re.sub(" ", paragraph).strip()
        if not para:
            return [], 0

        protected = self._protect(para)
        parts = self.split_re.split(protected)

        raw_sentences: list[str] = []
        i = 0
        while i < len(parts):
            body = parts[i]
            punct = parts[i + 1] if (i + 1 < len(parts)) else ""
            candidate = self._restore((body + punct).strip())
            if candidate:
                raw_sentences.append(candidate)
            i += 2

        kept: list[str] = []
        dropped = 0
        for sent in raw_sentences:
            sent = self.multispace_re.sub(" ", sent).strip()
            alpha_count = len(self.alpha_re.findall(sent))
            if len(sent) < self.min_chars or alpha_count < self.min_alpha:
                dropped += 1
                continue
            kept.append(sent)
        return kept, dropped


def segment_corpus(cfg: dict, logger) -> dict:
    """Segment data/cleaned/corpus_clean_paragraphs.txt into one sentence per line."""
    in_path = resolve_path(cfg["paths"]["cleaned_corpus"])
    out_path = resolve_path(cfg["paths"]["final_corpus"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    segmenter = IndicSentenceSegmenter(cfg)
    total_paragraphs = 0
    total_sentences = 0
    dropped_fragments = 0
    samples: list[dict] = []

    total_bytes = in_path.stat().st_size
    with in_path.open("r", encoding="utf-8", errors="replace") as fin, out_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as fout:
        pbar = tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Segmenting Sentences")
        for line in fin:
            pbar.update(len(line.encode("utf-8")))
            para = line.strip()
            if not para:
                continue
            total_paragraphs += 1
            sents, dropped = segmenter.segment_paragraph(para)
            dropped_fragments += dropped
            for s in sents:
                fout.write(s + "\n")
                total_sentences += 1

            # Capture multi-sentence sample demonstrations for the report
            if len(samples) < 5 and len(sents) >= 3 and len(para) <= 600:
                samples.append({"paragraph": para, "sentences": sents})
        pbar.close()

    stats = {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "total_paragraphs": total_paragraphs,
        "total_sentences": total_sentences,
        "avg_sentences_per_paragraph": round(
            (total_sentences / total_paragraphs) if total_paragraphs else 0.0, 3
        ),
        "dropped_degenerate_fragments": dropped_fragments,
        "sample_segmentations": samples,
    }
    save_json(stats, resolve_path(cfg["paths"]["metrics_dir"]) / "segmentation_stats.json")
    logger.info(
        f"Segmented {total_paragraphs:,} paragraphs -> {total_sentences:,} sentences "
        f"(avg {stats['avg_sentences_per_paragraph']} sent/para, dropped {dropped_fragments:,} fragments)."
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment cleaned Indic paragraphs into sentences.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    logger = setup_logger(
        "06_sentence_segmenter", resolve_path(cfg["paths"]["logs_dir"]) / "segmentation.log"
    )
    segment_corpus(cfg, logger)


if __name__ == "__main__":
    main()
