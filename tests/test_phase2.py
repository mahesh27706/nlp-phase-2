"""Unit tests for Phase 2 NLP models (Language Models, Causal Masking, BiLSTM-CRF, Span F1)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lm_mod = _load_module("phase2_lm", "scripts/11_phase2_language_models.py")
ner_mod = _load_module("phase2_ner", "scripts/12_phase2_ner.py")


def test_trigram_lm_probabilities_and_nll() -> None:
    lm = lm_mod.InterpolatedTrigramLM(vocab_size=20)
    lm.fit([[2, 4, 5, 6, 3], [2, 4, 5, 7, 3]])
    total_prob = sum(lm.prob((4, 5), tok) for tok in range(20))
    assert math.isclose(total_prob, 1.0, rel_tol=1e-4)
    nll, cnt = lm.evaluate_nll([[2, 4, 5, 6, 3]])
    assert cnt == 4
    assert nll > 0.0


def test_minigpt_causal_masking_strict() -> None:
    torch.manual_seed(0)
    model = lm_mod.MiniGPTLanguageModel(
        vocab_size=32, max_seq_len=16, d_model=16, n_heads=2, n_layers=2, d_ff=32, dropout=0.0
    )
    model.eval()
    x1 = torch.tensor([[2, 5, 6, 7, 8, 9]], dtype=torch.long)
    x2 = torch.tensor([[2, 5, 6, 19, 20, 21]], dtype=torch.long)
    with torch.no_grad():
        out1 = model(x1)
        out2 = model(x2)
    # Changing tokens at positions >=3 must not affect logits at positions 0, 1, 2
    assert torch.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-5)


def test_lstm_lm_output_shape() -> None:
    model = lm_mod.LSTMLanguageModel(vocab_size=50, embed_dim=16, hidden_dim=32, num_layers=2, dropout=0.0)
    x = torch.randint(0, 50, (3, 10))
    out = model(x)
    assert out.shape == (3, 10, 50)


def test_crf_loss_nonnegative_and_viterbi_decode() -> None:
    torch.manual_seed(7)
    model = ner_mod.BiLSTMCRF(vocab_size=25, char_vocab_size=20, word_dim=16, char_dim=8, char_out_dim=8, hidden_dim=16)
    word_ids = torch.tensor([[2, 3, 4, 0], [5, 6, 7, 8]], dtype=torch.long)
    char_ids = torch.randint(1, 20, (2, 4, 5))
    tags = torch.tensor([[1, 2, 0, 0], [5, 0, 3, 4]], dtype=torch.long)
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]], dtype=torch.bool)

    loss = model(word_ids, char_ids, tags, mask)
    assert float(loss.item()) >= 0.0

    preds = model.predict(word_ids, char_ids, mask)
    assert len(preds) == 2
    assert len(preds[0]) == 3
    assert len(preds[1]) == 4
    assert all(0 <= t < ner_mod.NUM_TAGS for seq in preds for t in seq)


def test_conll_span_f1_exact_matching() -> None:
    gold = [["B-PER", "I-PER", "O", "B-LOC", "O"], ["B-ORG", "I-ORG", "O"]]
    pred = [["B-PER", "I-PER", "O", "B-LOC", "O"], ["B-ORG", "O", "O"]]
    metrics = ner_mod.compute_span_f1(gold, pred)
    assert metrics["per_class"]["PER"]["f1"] == 100.0
    assert metrics["per_class"]["LOC"]["f1"] == 100.0
    assert metrics["per_class"]["ORG"]["f1"] == 0.0
    assert math.isclose(metrics["micro_f1"], 66.67, rel_tol=1e-2)
