"""Unit tests for Indic Unicode normalization, ZWJ/ZWNJ preservation, and cleaning pipeline."""

from __future__ import annotations

import importlib.util
import sys
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config

_clean_spec = importlib.util.spec_from_file_location(
    "cleaner_mod", PROJECT_ROOT / "scripts" / "05_clean_corpus.py"
)
_clean_mod = importlib.util.module_from_spec(_clean_spec)
assert _clean_spec and _clean_spec.loader
_clean_spec.loader.exec_module(_clean_mod)

_ttc_spec = importlib.util.spec_from_file_location(
    "ttc_mod", PROJECT_ROOT / "scripts" / "03_type_token_coverage.py"
)
_ttc_mod = importlib.util.module_from_spec(_ttc_spec)
assert _ttc_spec and _ttc_spec.loader
_ttc_spec.loader.exec_module(_ttc_mod)

CFG = load_config(PROJECT_ROOT / "config.yaml")


def test_preserves_internal_zwj_and_zwnj():
    # Valid ZWJ/ZWNJ between Telugu letters/virama must survive cleaning and tokenization
    word_with_zwj = "విద్యుత్\u200Dశక్తి"
    word_with_zwnj = "సత్\u200Cప్రవర్తన"
    line = f"{word_with_zwj} మరియు {word_with_zwnj} ముఖ్యమైనవి."
    cleaned, reason = _clean_mod.clean_paragraph(line, CFG)
    assert cleaned is not None and reason == ""
    assert word_with_zwj in cleaned
    assert word_with_zwnj in cleaned

    indic_re = _ttc_mod.build_indic_word_regex(CFG)
    tokens = _ttc_mod.tokenize_line(cleaned, "clean", indic_re)
    assert word_with_zwj in tokens
    assert word_with_zwnj in tokens


def test_strips_stray_invisible_and_boundary_zwj():
    # Leading/trailing ZWJ, zero-width space \u200B, BOM \uFEFF, and soft hyphen \u00AD must be stripped
    dirty = "\uFEFF\u200Dతెలుగు\u200B భాష\u00AD ఎంతో\u200C చక్కనిది."
    cleaned, _ = _clean_mod.clean_paragraph(dirty, CFG)
    assert cleaned is not None
    assert "\uFEFF" not in cleaned
    assert "\u200B" not in cleaned
    assert "\u00AD" not in cleaned
    assert not cleaned.startswith("\u200D")
    assert "భాష" in cleaned


def test_nfc_normalization_applied():
    decomposed = unicodedata.normalize("NFD", "తెలుగు సాహిత్యం చరిత్ర")
    cleaned, _ = _clean_mod.clean_paragraph(decomposed, CFG)
    assert cleaned is not None
    assert unicodedata.is_normalized("NFC", cleaned)


def test_removes_html_urls_citations_and_emojis():
    noisy = (
        "<p>తెలుగు భాష &amp; సంస్కృతి [1][citation needed] "
        "https://te.wikipedia.org/wiki/Telugu 😊 ఎంతో గొప్పది!</p>"
    )
    cleaned, _ = _clean_mod.clean_paragraph(noisy, CFG)
    assert cleaned is not None
    assert "<p>" not in cleaned
    assert "https://" not in cleaned
    assert "[1]" not in cleaned
    assert "citation needed" not in cleaned
    assert "😊" not in cleaned
    assert "&amp;" not in cleaned
    assert cleaned.endswith("!")


def test_filters_english_and_low_indic_ratio_lines():
    english_line = "This is a completely English sentence with maybe తెలుగు word."
    cleaned, reason = _clean_mod.clean_paragraph(english_line, CFG)
    assert cleaned is None
    assert reason == "low_indic_ratio"


def test_preserves_sentence_ending_punctuation_while_normalizing():
    line = "“తెలుగు భాష ఎంతో మధురమైనది!!” ఆమె అంది..."
    cleaned, _ = _clean_mod.clean_paragraph(line, CFG)
    assert cleaned is not None
    assert "!!" not in cleaned
    assert "!" in cleaned
    assert '"' in cleaned
