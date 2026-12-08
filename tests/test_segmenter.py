"""Unit tests covering 14 tricky Indic sentence segmentation edge cases."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config

_seg_spec = importlib.util.spec_from_file_location(
    "seg_mod", PROJECT_ROOT / "scripts" / "06_sentence_segmenter.py"
)
_seg_mod = importlib.util.module_from_spec(_seg_spec)
assert _seg_spec and _seg_spec.loader
_seg_spec.loader.exec_module(_seg_mod)

CFG = load_config(PROJECT_ROOT / "config.yaml")
SEGMENTER = _seg_mod.IndicSentenceSegmenter(CFG)


def test_01_basic_telugu_multi_sentence():
    para = "తెలుగు ద్రావిడ భాషా కుటుంబంలోని భాష. దీనిని కోట్లాది మంది మాట్లాడతారు. ఇది చాలా మధురమైనది!"
    sents, dropped = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 3
    assert dropped == 0


def test_02_telugu_honorific_doctor_abbreviation():
    para = "డా. రాధాకృష్ణన్ గొప్ప తత్వవేత్త. ఆయన అందరికీ ఆదర్శం."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert sents[0].startswith("డా. రాధాకృష్ణన్")


def test_03_telugu_sri_and_prof_abbreviations():
    para = "ప్రొ. శర్మ మరియు శ్రీ. రావు ఈ సమావేశంలో పాల్గొన్నారు. చర్చ ఫలప్రదమైంది."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2


def test_04_english_honorifics_inside_telugu_prose():
    para = "Dr. రాజేష్ మరియు Prof. రమేష్ ఈ ప్రాజెక్టుకు మార్గదర్శకులు. వారి కృషి అభినందనీయం."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert "Dr. రాజేష్" in sents[0]


def test_05_multi_dot_telugu_abbreviations():
    para = "ఈ కట్టడం క్రీ.శ. 1163 లో నిర్మించబడింది. హైదరాబాద్ నుండి దూరం 150 కి.మీ. మాత్రమే."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert "క్రీ.శ. 1163" in sents[0]
    assert "150 కి.మీ. మాత్రమే." in sents[1]


def test_06_multi_dot_latin_abbreviations():
    para = "భారతదేశం మరియు U.S. మధ్య ఒప్పందం కుదిరింది. ఇది కీలక మలుపు."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert "U.S." in sents[0]


def test_07_telugu_single_akshara_initials():
    para = "కె. వి. రావు ప్రముఖ రచయిత. ఆయన అనేక పుస్తకాలు రాశారు."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert sents[0].startswith("కె. వి. రావు")


def test_08_latin_initials_in_mixed_text():
    para = "A. B. Rao కొత్త డైరెక్టర్‌గా నియమితులయ్యారు. వారికి శుభాకాంక్షలు."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert sents[0].startswith("A. B. Rao")


def test_09_decimals_percentages_and_versions():
    para = "గత ఏడాది వృద్ధి రేటు 7.5% గా నమోదైంది. పై విలువ 3.14159 మరియు వెర్షన్ 2.4.1 విడుదలైంది."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert "7.5%" in sents[0]
    assert "3.14159" in sents[1] and "2.4.1" in sents[1]


def test_10_ellipses_do_not_create_empty_fragments():
    para = "అతను కాసేపు ఆలోచించి... చివరికి సమాధానం చెప్పాడు. అందరూ ఆశ్చర్యపోయారు."
    sents, dropped = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert dropped == 0
    assert "ఆలోచించి... చివరికి" in sents[0]


def test_11_repeated_question_and_exclamation_marks():
    para = "మీరు నిజంగా వెళ్తున్నారా?! నాకు నమ్మకం కలగడం లేదు!! దయచేసి ఆగండి."
    sents, dropped = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 3
    assert dropped == 0
    assert sents[0].endswith("?!")
    assert sents[1].endswith("!!")


def test_12_quoted_speech_and_parentheses_attached():
    para = 'ఆమె నవ్వుతూ "నేను తప్పకుండా వస్తాను." అని చెప్పింది (అందరూ సంతోషించారు.) ఆ తర్వాత కార్యక్రమం మొదలైంది.'
    sents, _ = SEGMENTER.segment_paragraph(para)
    # Closing quote and closing parenthesis must remain attached, not start a new line
    assert not sents[1].startswith('"')
    assert not sents[1].startswith(")")


def test_13_secondary_danda_terminator_supported():
    para = "తెలుగు సాహిత్యం అత్యంత ప్రాచీనమైనది। కవులు ఎన్నో కావ్యాలు రచించారు."
    sents, _ = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2


def test_14_drops_degenerate_fragments():
    para = "తెలుగు భాష గొప్పది. ! . క. ఇది రెండవ వాక్యం."
    sents, dropped = SEGMENTER.segment_paragraph(para)
    assert len(sents) == 2
    assert dropped >= 1
