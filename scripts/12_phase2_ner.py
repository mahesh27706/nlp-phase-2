"""Phase 2 — Step 12: Telugu Named Entity Recognition (BiLSTM-CRF + Embedding Ablation + Corpus Extraction)."""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import regex
import requests
import torch
import torch.nn as nn
from gensim.models import FastText, KeyedVectors
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, load_config, resolve_path, save_json, setup_logger

ID_TO_TAG = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
TAG_TO_ID = {t: i for i, t in enumerate(ID_TO_TAG)}
NUM_TAGS = len(ID_TO_TAG)

NAAMAPADAM_PARQUET_URLS = {
    "train": "https://huggingface.co/api/datasets/ai4bharat/naamapadam/parquet/te/train/0.parquet",
    "val": "https://huggingface.co/api/datasets/ai4bharat/naamapadam/parquet/te/validation/0.parquet",
    "test": "https://huggingface.co/api/datasets/ai4bharat/naamapadam/parquet/te/test/0.parquet",
}


# ---------------------------------------------------------------------------
# CoNLL Span-Level Entity F1 Evaluation (Pure Python)
# ---------------------------------------------------------------------------
def extract_entity_spans(tag_seq: list[str]) -> list[tuple[str, int, int]]:
    """Extract (type, start, end_exclusive) spans from an IOB2 tag sequence."""
    spans: list[tuple[str, int, int]] = []
    cur_type: str | None = None
    cur_start: int = 0

    for idx, tag in enumerate(tag_seq):
        if tag.startswith("B-"):
            if cur_type is not None:
                spans.append((cur_type, cur_start, idx))
            cur_type = tag[2:]
            cur_start = idx
        elif tag.startswith("I-"):
            etype = tag[2:]
            if cur_type is None:
                cur_type = etype
                cur_start = idx
            elif cur_type != etype:
                spans.append((cur_type, cur_start, idx))
                cur_type = etype
                cur_start = idx
        else:
            if cur_type is not None:
                spans.append((cur_type, cur_start, idx))
                cur_type = None
    if cur_type is not None:
        spans.append((cur_type, cur_start, len(tag_seq)))
    return spans


def compute_span_f1(gold_seqs: list[list[str]], pred_seqs: list[list[str]]) -> dict:
    """Compute exact span-level Micro/Macro Precision, Recall, F1 and per-class metrics."""
    tp_by_type: Counter[str] = Counter()
    fp_by_type: Counter[str] = Counter()
    fn_by_type: Counter[str] = Counter()

    for g_tags, p_tags in zip(gold_seqs, pred_seqs):
        g_set = set(extract_entity_spans(g_tags))
        p_set = set(extract_entity_spans(p_tags))
        for span in g_set & p_set:
            tp_by_type[span[0]] += 1
        for span in p_set - g_set:
            fp_by_type[span[0]] += 1
        for span in g_set - p_set:
            fn_by_type[span[0]] += 1

    per_class = {}
    for etype in ["PER", "LOC", "ORG"]:
        tp = tp_by_type[etype]
        fp = fp_by_type[etype]
        fn = fn_by_type[etype]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[etype] = {
            "precision": round(100.0 * prec, 2),
            "recall": round(100.0 * rec, 2),
            "f1": round(100.0 * f1, 2),
            "support": tp + fn,
        }

    tot_tp = sum(tp_by_type.values())
    tot_fp = sum(fp_by_type.values())
    tot_fn = sum(fn_by_type.values())
    m_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    m_rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = (2 * m_prec * m_rec / (m_prec + m_rec)) if (m_prec + m_rec) > 0 else 0.0
    macro_f1 = sum(per_class[k]["f1"] for k in ("PER", "LOC", "ORG")) / 3.0

    return {
        "micro_precision": round(100.0 * m_prec, 2),
        "micro_recall": round(100.0 * m_rec, 2),
        "micro_f1": round(100.0 * micro_f1, 2),
        "macro_f1": round(macro_f1, 2),
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Vectorized Linear-Chain CRF & BiLSTM-CRF Architecture
# ---------------------------------------------------------------------------
class LinearChainCRF(nn.Module):
    """Batched Linear-Chain Conditional Random Field with START/END transitions."""

    def __init__(self, num_tags: int) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def _compute_log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, C = emissions.shape
        score = self.start_transitions + emissions[:, 0]  # (B, C)
        for t in range(1, T):
            broadcast_score = score.unsqueeze(2)  # (B, C, 1)
            broadcast_emit = emissions[:, t].unsqueeze(1)  # (B, 1, C)
            next_score = broadcast_score + self.transitions.unsqueeze(0) + broadcast_emit  # (B, C, C)
            next_score = torch.logsumexp(next_score, dim=1)  # (B, C)
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, next_score, score)
        score = score + self.end_transitions
        return torch.logsumexp(score, dim=1)  # (B,)

    def _compute_gold_score(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = emissions.shape
        batch_idx = torch.arange(B, device=emissions.device)
        score = self.start_transitions[tags[:, 0]] + emissions[batch_idx, 0, tags[:, 0]]
        for t in range(1, T):
            m = mask[:, t]
            trans_score = self.transitions[tags[:, t - 1], tags[:, t]]
            emit_score = emissions[batch_idx, t, tags[:, t]]
            score = score + (trans_score + emit_score) * m.float()
        last_idx = mask.long().sum(dim=1) - 1
        score = score + self.end_transitions[tags[batch_idx, last_idx]]
        return score

    def forward(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        log_z = self._compute_log_partition(emissions, mask)
        gold_score = self._compute_gold_score(emissions, tags, mask)
        return (log_z - gold_score).mean()

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        B, T, C = emissions.shape
        score = self.start_transitions + emissions[:, 0]  # (B, C)
        history: list[torch.Tensor] = []

        for t in range(1, T):
            broadcast_score = score.unsqueeze(2)  # (B, C, 1)
            next_score = broadcast_score + self.transitions.unsqueeze(0)  # (B, C, C)
            best_score, best_idx = next_score.max(dim=1)  # (B, C)
            best_score = best_score + emissions[:, t]
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, best_score, score)
            history.append(best_idx)

        score = score + self.end_transitions
        _, last_best_tag = score.max(dim=1)  # (B,)

        lengths = mask.long().sum(dim=1).tolist()
        best_paths: list[list[int]] = []
        for b in range(B):
            seq_len = lengths[b]
            best_tag = int(last_best_tag[b].item())
            path = [best_tag]
            for hist in reversed(history[: seq_len - 1]):
                best_tag = int(hist[b, best_tag].item())
                path.append(best_tag)
            path.reverse()
            best_paths.append(path)
        return best_paths


class BiLSTMCRF(nn.Module):
    """Word + Character-CNN BiLSTM-CRF sequence labeler for Telugu NER."""

    def __init__(
        self,
        vocab_size: int,
        char_vocab_size: int,
        word_dim: int = 128,
        char_dim: int = 24,
        char_out_dim: int = 32,
        hidden_dim: int = 128,
        num_tags: int = NUM_TAGS,
        dropout: float = 0.35,
        pretrained_word_emb: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, word_dim, padding_idx=0)
        if pretrained_word_emb is not None:
            self.word_emb.weight.data.copy_(torch.from_numpy(pretrained_word_emb))

        self.char_emb = nn.Embedding(char_vocab_size, char_dim, padding_idx=0)
        self.char_conv = nn.Conv1d(char_dim, char_out_dim, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            word_dim + char_out_dim,
            hidden_dim,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim * 2, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def _emissions(self, word_ids: torch.Tensor, char_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, W = char_ids.shape
        w_vec = self.word_emb(word_ids)  # (B, T, word_dim)

        c_flat = char_ids.view(B * T, W)
        c_vec = self.char_emb(c_flat).transpose(1, 2)  # (B*T, char_dim, W)
        c_feat = torch.relu(self.char_conv(c_vec)).max(dim=2).values.view(B, T, -1)

        feats = self.drop(torch.cat([w_vec, c_feat], dim=-1))
        lengths = mask.long().sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(feats, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=T)
        return self.fc(self.drop(lstm_out))

    def forward(self, word_ids: torch.Tensor, char_ids: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emissions = self._emissions(word_ids, char_ids, mask)
        return self.crf(emissions, tags, mask)

    @torch.no_grad()
    def predict(self, word_ids: torch.Tensor, char_ids: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        self.eval()
        emissions = self._emissions(word_ids, char_ids, mask)
        return self.crf.decode(emissions, mask)


# ---------------------------------------------------------------------------
# Dataset & Batch Collation
# ---------------------------------------------------------------------------
class NERDataset(Dataset):
    def __init__(self, rows: list[tuple[list[str], list[int]]], word_to_id: dict[str, int], char_to_id: dict[str, int], max_word_len: int = 20) -> None:
        self.samples = []
        for tokens, tags in rows:
            if not tokens:
                continue
            w_ids = [word_to_id.get(t, 1) for t in tokens]
            c_ids = [[char_to_id.get(ch, 1) for ch in t[:max_word_len]] or [1] for t in tokens]
            self.samples.append((w_ids, c_ids, tags))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_ner(batch):
    B = len(batch)
    max_t = max(len(x[0]) for x in batch)
    max_w = max(len(c) for x in batch for c in x[1])
    max_w = max(max_w, 3)

    word_ids = torch.zeros((B, max_t), dtype=torch.long)
    char_ids = torch.zeros((B, max_t, max_w), dtype=torch.long)
    tags = torch.zeros((B, max_t), dtype=torch.long)
    mask = torch.zeros((B, max_t), dtype=torch.bool)

    for b, (w_seq, c_seq, t_seq) in enumerate(batch):
        L = len(w_seq)
        word_ids[b, :L] = torch.tensor(w_seq, dtype=torch.long)
        tags[b, :L] = torch.tensor(t_seq, dtype=torch.long)
        mask[b, :L] = True
        for t, chs in enumerate(c_seq):
            char_ids[b, t, : len(chs)] = torch.tensor(chs, dtype=torch.long)
    return word_ids, char_ids, tags, mask


def ensure_naamapadam(ner_dir: Path, logger) -> dict[str, Path]:
    ner_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, url in NAAMAPADAM_PARQUET_URLS.items():
        p = ner_dir / f"{split}.parquet"
        if not p.exists() or p.stat().st_size < 10_000:
            logger.info(f"Downloading Naamapadam Telugu {split} split from {url} ...")
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            p.write_bytes(resp.content)
        paths[split] = p
    return paths


def load_parquet_rows(path: Path, max_rows: int | None = None) -> list[tuple[list[str], list[int]]]:
    df = pd.read_parquet(path)
    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[:max_rows]
    rows = []
    for _, r in df.iterrows():
        toks = [str(t) for t in r["tokens"]][:120]
        tags = [int(x) for x in r["ner_tags"]][:120]
        if len(toks) == len(tags) and len(toks) > 0:
            rows.append((toks, tags))
    return rows


def build_embedding_matrix(
    word_to_id: dict[str, int],
    dim: int,
    mode: str,
    w2v_kv: KeyedVectors | None = None,
    ft_model: FastText | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 0.1, size=(len(word_to_id), dim)).astype(np.float32)
    mat[0] = 0.0  # PAD

    hits_exact = 0
    hits_subword = 0
    total_real = len(word_to_id) - 2  # exclude PAD, UNK

    for w, idx in word_to_id.items():
        if idx < 2:
            continue
        if mode == "word2vec" and w2v_kv is not None:
            if w in w2v_kv:
                mat[idx] = w2v_kv[w]
                hits_exact += 1
        elif mode == "fasttext" and ft_model is not None:
            if w in ft_model.wv:
                mat[idx] = ft_model.wv[w]
                hits_exact += 1
            else:
                try:
                    vec = ft_model.wv.get_vector(w)
                    if np.linalg.norm(vec) > 0:
                        mat[idx] = vec
                        hits_subword += 1
                except KeyError:
                    pass

    stats = {
        "vocab_size": len(word_to_id),
        "exact_hits": hits_exact,
        "subword_oov_hits": hits_subword,
        "total_covered": hits_exact + hits_subword,
        "coverage_pct": round(100.0 * (hits_exact + hits_subword) / max(1, total_real), 2),
    }
    return mat, stats


def train_and_eval_ner(
    label: str,
    init_mode: str,
    train_ds: NERDataset,
    val_ds: NERDataset,
    test_ds: NERDataset,
    word_to_id: dict[str, int],
    char_to_id: dict[str, int],
    w2v_kv: KeyedVectors | None,
    ft_model: FastText | None,
    ner_cfg: dict,
    seed: int,
    logger,
) -> tuple[dict, BiLSTMCRF]:
    torch.manual_seed(seed)
    dim = 128
    emb_mat, cov_stats = build_embedding_matrix(word_to_id, dim, init_mode, w2v_kv=w2v_kv, ft_model=ft_model, seed=seed)

    model = BiLSTMCRF(
        vocab_size=len(word_to_id),
        char_vocab_size=len(char_to_id),
        word_dim=dim,
        hidden_dim=int(ner_cfg["hidden_dim"]),
        pretrained_word_emb=emb_mat,
    )
    train_loader = DataLoader(train_ds, batch_size=int(ner_cfg["batch_size"]), shuffle=True, collate_fn=collate_ner)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate_ner)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, collate_fn=collate_ner)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(ner_cfg["lr"]), weight_decay=1e-4)
    epochs = int(ner_cfg["epochs"])

    best_val_f1 = -1.0
    best_state = None
    history = []
    t0 = time.perf_counter()

    def run_eval(loader):
        gold_all, pred_all = [], []
        for w_ids, c_ids, tags, mask in loader:
            preds = model.predict(w_ids, c_ids, mask)
            lengths = mask.long().sum(dim=1).tolist()
            for b, L in enumerate(lengths):
                gold_all.append([ID_TO_TAG[t] for t in tags[b, :L].tolist()])
                pred_all.append([ID_TO_TAG[t] for t in preds[b]])
        return compute_span_f1(gold_all, pred_all)

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for w_ids, c_ids, tags, mask in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(w_ids, c_ids, tags, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tot_loss += float(loss.item())
        avg_loss = tot_loss / max(1, len(train_loader))
        val_metrics = run_eval(val_loader)
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "val_micro_f1": val_metrics["micro_f1"]})
        logger.info(f"[{label}] Epoch {ep}/{epochs} | loss={avg_loss:.4f} | val_micro_f1={val_metrics['micro_f1']}%")
        if val_metrics["micro_f1"] >= best_val_f1:
            best_val_f1 = val_metrics["micro_f1"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = run_eval(test_loader)
    elapsed = round(time.perf_counter() - t0, 2)
    logger.info(
        f"[{label}] TEST Micro-F1={test_metrics['micro_f1']}% | Macro-F1={test_metrics['macro_f1']}% "
        f"| PER={test_metrics['per_class']['PER']['f1']}%, LOC={test_metrics['per_class']['LOC']['f1']}%, ORG={test_metrics['per_class']['ORG']['f1']}% ({elapsed}s)"
    )

    result = {
        "model": label,
        "init_mode": init_mode,
        "embedding_coverage": cov_stats,
        "train_time_sec": elapsed,
        "best_val_micro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "history": history,
    }
    return result, model


def extract_entities_from_phase1_corpus(
    model: BiLSTMCRF,
    corpus_path: Path,
    word_to_id: dict[str, int],
    char_to_id: dict[str, int],
    sample_size: int,
    logger,
) -> dict:
    """Run trained BiLSTM-CRF on Phase-1 Telugu Wikipedia sentences to extract real entities."""
    logger.info(f"Running NER inference over {sample_size:,} Phase-1 cleaned sentences ...")
    # Note: Python's built-in re \\w splits Telugu vowel matras (category Mc/Mn); regex \\p{L}\\p{M} keeps words intact.
    tok_splitter = regex.compile(r"[\p{L}\p{M}\p{N}]+|[^\s\p{L}\p{M}\p{N}]")

    sentences_toks: list[list[str]] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= sample_size:
                break
            s = line.strip()
            if not s:
                continue
            toks = tok_splitter.findall(s)[:100]
            if len(toks) >= 3:
                sentences_toks.append(toks)

    dummy_ds = NERDataset([(t, [0] * len(t)) for t in sentences_toks], word_to_id, char_to_id)
    loader = DataLoader(dummy_ds, batch_size=256, shuffle=False, collate_fn=collate_ner)

    entity_counters: dict[str, Counter[str]] = {"PER": Counter(), "LOC": Counter(), "ORG": Counter()}
    showcase: list[dict] = []

    sent_idx = 0
    for w_ids, c_ids, _, mask in loader:
        preds = model.predict(w_ids, c_ids, mask)
        for pred_seq in preds:
            toks = sentences_toks[sent_idx]
            sent_idx += 1
            tags_str = [ID_TO_TAG[p] for p in pred_seq]
            spans = extract_entity_spans(tags_str)
            sent_ents = []
            for etype, st, en in spans:
                surface = " ".join(toks[st:en]).strip()
                if len(surface) >= 2:
                    entity_counters[etype][surface] += 1
                    sent_ents.append({"text": surface, "type": etype})
            if len(sent_ents) >= 3 and len(showcase) < 15 and len(toks) <= 24:
                showcase.append({
                    "sentence": " ".join(toks),
                    "tokens": toks,
                    "tags": tags_str,
                    "entities": sent_ents,
                })

    return {
        "sentences_scanned": len(sentences_toks),
        "total_entities_extracted": sum(sum(c.values()) for c in entity_counters.values()),
        "counts_by_type": {k: sum(v.values()) for k, v in entity_counters.items()},
        "unique_by_type": {k: len(v) for k, v in entity_counters.items()},
        "top_entities": {
            k: [{"entity": ent, "count": cnt} for ent, cnt in c.most_common(15)]
            for k, c in entity_counters.items()
        },
        "showcase_sentences": showcase,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Step 12: BiLSTM-CRF Telugu NER & Ablation.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    parser.add_argument("--refresh-best-harvest", action="store_true", help="Re-train winning Word2Vec NER model & refresh Phase-1 entity harvest.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    p2_paths = cfg["phase2"]["paths"]
    ner_cfg = cfg["phase2"]["ner"]
    seed = int(cfg["phase2"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(12, os.cpu_count() or 8))

    logger = setup_logger("12_phase2_ner", resolve_path(p2_paths["logs_dir"]) / "12_ner.log")
    ner_dir = resolve_path(p2_paths["ner_data_dir"])
    models_dir = resolve_path(p2_paths["models_dir"])

    pq_paths = ensure_naamapadam(ner_dir, logger)
    train_rows = load_parquet_rows(pq_paths["train"], max_rows=int(ner_cfg["max_train_sentences"]))
    val_rows = load_parquet_rows(pq_paths["val"], max_rows=int(ner_cfg["max_val_sentences"]))
    test_rows = load_parquet_rows(pq_paths["test"], max_rows=int(ner_cfg["max_test_sentences"]))
    logger.info(f"Loaded Naamapadam Telugu NER: train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,}")

    # Build vocabularies from NER training split
    word_counts: Counter[str] = Counter()
    char_set: set[str] = set()
    for toks, _ in train_rows:
        word_counts.update(toks)
        for t in toks:
            char_set.update(t)

    word_to_id = {"<pad>": 0, "<unk>": 1}
    for w, c in word_counts.most_common():
        if c >= 1:
            word_to_id[w] = len(word_to_id)

    char_to_id = {"<pad>": 0, "<unk>": 1}
    for ch in sorted(char_set):
        char_to_id[ch] = len(char_to_id)

    train_ds = NERDataset(train_rows, word_to_id, char_to_id)
    val_ds = NERDataset(val_rows, word_to_id, char_to_id)
    test_ds = NERDataset(test_rows, word_to_id, char_to_id)

    w2v_kv = KeyedVectors.load(str(models_dir / "w2v_skipgram.kv"), mmap="r")
    out_path = resolve_path(p2_paths["metrics_dir"]) / "ner_summary.json"

    if args.refresh_best_harvest and out_path.exists():
        import json
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        res_w2v, best_model = train_and_eval_ner(
            "BiLSTM-CRF (Word2Vec Skip-gram Init)", "word2vec",
            train_ds, val_ds, test_ds, word_to_id, char_to_id, w2v_kv, None, ner_cfg, seed, logger,
        )
        existing["ablation_results"][1] = res_w2v
        summary = existing
    else:
        ft_model = FastText.load(str(models_dir / "fasttext_sg.model"))
        res_rand, m_rand = train_and_eval_ner(
            "BiLSTM-CRF (Random Init)", "random",
            train_ds, val_ds, test_ds, word_to_id, char_to_id, None, None, ner_cfg, seed, logger,
        )
        res_w2v, m_w2v = train_and_eval_ner(
            "BiLSTM-CRF (Word2Vec Skip-gram Init)", "word2vec",
            train_ds, val_ds, test_ds, word_to_id, char_to_id, w2v_kv, None, ner_cfg, seed, logger,
        )
        res_ft, m_ft = train_and_eval_ner(
            "BiLSTM-CRF (FastText Subword Init)", "fasttext",
            train_ds, val_ds, test_ds, word_to_id, char_to_id, None, ft_model, ner_cfg, seed, logger,
        )
        best_pair = max([(res_rand, m_rand), (res_w2v, m_w2v), (res_ft, m_ft)], key=lambda x: x[0]["test_metrics"]["micro_f1"])
        best_model = best_pair[1]
        summary = {
            "dataset": {
                "name": "ai4bharat/naamapadam (te)",
                "train_sentences": len(train_rows),
                "val_sentences": len(val_rows),
                "test_sentences": len(test_rows),
                "word_vocab_size": len(word_to_id),
                "char_vocab_size": len(char_to_id),
                "tags": ID_TO_TAG,
            },
            "ablation_results": [res_rand, res_w2v, res_ft],
        }

    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "word_to_id": word_to_id,
            "char_to_id": char_to_id,
            "hidden_dim": int(ner_cfg["hidden_dim"]),
            "id_to_tag": ID_TO_TAG,
        },
        models_dir / "bilstm_crf_ner.pt",
    )

    corpus_ner = extract_entities_from_phase1_corpus(
        best_model,
        resolve_path(cfg["paths"]["final_corpus"]),
        word_to_id,
        char_to_id,
        int(ner_cfg["corpus_inference_sample"]),
        logger,
    )
    summary["phase1_corpus_extraction"] = corpus_ner
    save_json(summary, out_path)
    logger.info(f"Saved NER ablation & Phase-1 entity extraction to {out_path}")


if __name__ == "__main__":
    main()
