"""Phase 2 — Step 11: Telugu Language Models (Smoothed Trigram vs. LSTM vs. Mini-GPT Transformer)."""

from __future__ import annotations

import argparse
import math
import os
import pickle
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, load_config, resolve_path, save_json, setup_logger


# ---------------------------------------------------------------------------
# 1. Statistical Interpolated Trigram Language Model
# ---------------------------------------------------------------------------
class InterpolatedTrigramLM:
    """Linearly interpolated 1/2/3-gram language model over SentencePiece subword IDs."""

    def __init__(self, vocab_size: int, lambdas: tuple[float, float, float, float] = (0.58, 0.27, 0.14, 0.01)) -> None:
        self.vocab_size = vocab_size
        self.lambdas = lambdas
        self.unigram: Counter[int] = Counter()
        self.total_unigrams: int = 0
        self.bigram: dict[int, Counter[int]] = defaultdict(Counter)
        self.bigram_totals: Counter[int] = Counter()
        self.trigram: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
        self.trigram_totals: Counter[tuple[int, int]] = Counter()

    def fit(self, sequences: list[list[int]]) -> None:
        for seq in sequences:
            for i, tok in enumerate(seq):
                self.unigram[tok] += 1
                self.total_unigrams += 1
                if i >= 1:
                    prev1 = seq[i - 1]
                    self.bigram[prev1][tok] += 1
                    self.bigram_totals[prev1] += 1
                if i >= 2:
                    ctx2 = (seq[i - 2], seq[i - 1])
                    self.trigram[ctx2][tok] += 1
                    self.trigram_totals[ctx2] += 1

    def prob(self, ctx2: tuple[int, int], tok: int) -> float:
        l3, l2, l1, l0 = self.lambdas
        p1 = self.unigram.get(tok, 0) / max(1, self.total_unigrams)
        prev1 = ctx2[1]
        b_tot = self.bigram_totals.get(prev1, 0)
        p2 = (self.bigram[prev1].get(tok, 0) / b_tot) if b_tot > 0 else p1
        t_tot = self.trigram_totals.get(ctx2, 0)
        p3 = (self.trigram[ctx2].get(tok, 0) / t_tot) if t_tot > 0 else p2
        return l3 * p3 + l2 * p2 + l1 * p1 + l0 * (1.0 / self.vocab_size)

    def evaluate_nll(self, sequences: list[list[int]]) -> tuple[float, int]:
        total_nll = 0.0
        count = 0
        for seq in sequences:
            for i in range(1, len(seq)):
                c0 = seq[i - 2] if i >= 2 else 2  # BOS
                c1 = seq[i - 1]
                p = self.prob((c0, c1), seq[i])
                total_nll -= math.log(max(p, 1e-12))
                count += 1
        return total_nll / max(1, count), count

    def tune_lambdas(self, val_sequences: list[list[int]]) -> tuple[float, float, float, float]:
        candidates = [
            (0.65, 0.22, 0.12, 0.01),
            (0.55, 0.30, 0.14, 0.01),
            (0.45, 0.35, 0.18, 0.02),
            (0.70, 0.20, 0.09, 0.01),
        ]
        sample = val_sequences[:1000]
        best_l = self.lambdas
        best_nll = float("inf")
        for cand in candidates:
            self.lambdas = cand
            nll, _ = self.evaluate_nll(sample)
            if nll < best_nll:
                best_nll = nll
                best_l = cand
        self.lambdas = best_l
        return best_l

    def generate(self, prompt_ids: list[int], max_new_tokens: int = 24, temperature: float = 0.85, top_k: int = 25, eos_id: int = 3, seed: int = 42) -> list[int]:
        rng = random.Random(seed)
        seq = [2] + list(prompt_ids)
        for _ in range(max_new_tokens):
            ctx = (seq[-2] if len(seq) >= 2 else 2, seq[-1])
            dist: dict[int, float] = {}
            if ctx in self.trigram:
                for tok, c in self.trigram[ctx].most_common(top_k):
                    dist[tok] = self.prob(ctx, tok)
            if len(dist) < top_k and ctx[1] in self.bigram:
                for tok, _ in self.bigram[ctx[1]].most_common(top_k):
                    if tok not in dist:
                        dist[tok] = self.prob(ctx, tok)
            if not dist:
                for tok, _ in self.unigram.most_common(top_k):
                    dist[tok] = self.prob(ctx, tok)
            items = [(t, p) for t, p in dist.items() if t not in (0, 1, 2)]
            if not items:
                break
            toks, probs = zip(*items)
            scaled = [math.pow(max(p, 1e-12), 1.0 / max(temperature, 0.1)) for p in probs]
            nxt = rng.choices(toks, weights=scaled, k=1)[0]
            if nxt == eos_id:
                break
            seq.append(nxt)
        return seq[1:]


# ---------------------------------------------------------------------------
# 2. PyTorch 2-Layer LSTM Language Model (Weight-Tied Bottleneck)
# ---------------------------------------------------------------------------
class LSTMLanguageModel(nn.Module):
    """2-layer LSTM causal language model with bottleneck projection tied to embeddings."""

    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 256, num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.proj = nn.Linear(hidden_dim, embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.head.weight = self.emb.weight  # weight tying reduces params & improves generalization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.emb(x))
        out, _ = self.lstm(h)
        out = self.drop(torch.tanh(self.proj(out)))
        return self.head(out)


# ---------------------------------------------------------------------------
# 3. PyTorch Mini-GPT Causal Transformer Language Model
# ---------------------------------------------------------------------------
class CausalSelfAttentionBlock(nn.Module):
    """Pre-norm Transformer decoder block using PyTorch scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = dropout
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.out_proj(attn)
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPTLanguageModel(nn.Module):
    """Compact decoder-only Transformer LM trained from scratch on Telugu subwords."""

    def __init__(self, vocab_size: int, max_seq_len: int = 64, d_model: int = 160, n_heads: int = 4, n_layers: int = 3, d_ff: int = 480, dropout: float = 0.1) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([CausalSelfAttentionBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.drop(self.tok_emb(x) + self.pos_emb(pos))
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# Data Packing & Evaluation Helpers
# ---------------------------------------------------------------------------
def encode_corpus_lines(path: Path, sp: spm.SentencePieceProcessor, max_lines: int) -> tuple[list[list[int]], int]:
    seqs: list[list[int]] = []
    total_chars = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_lines:
                break
            s = line.strip()
            if not s:
                continue
            total_chars += len(s)
            ids = [2] + sp.encode(s, out_type=int) + [3]  # <s> ... </s>
            seqs.append(ids)
    return seqs, total_chars


def pack_sequences(seqs: list[list[int]], seq_len: int) -> TensorDataset:
    flat: list[int] = []
    for s in seqs:
        flat.extend(s)
    block = seq_len + 1
    n_blocks = len(flat) // block
    flat = flat[: n_blocks * block]
    arr = torch.tensor(flat, dtype=torch.long).view(n_blocks, block)
    return TensorDataset(arr[:, :-1], arr[:, 1:])


@torch.no_grad()
def evaluate_neural_lm(model: nn.Module, loader: DataLoader, vocab_size: int) -> tuple[float, int]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for xb, yb in loader:
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(yb.numel())
    return total_loss / max(1, total_tokens), total_tokens


@torch.no_grad()
def generate_neural_text(
    model: nn.Module,
    sp: spm.SentencePieceProcessor,
    prompt: str,
    max_new_tokens: int = 24,
    temperature: float = 0.85,
    top_k: int = 30,
    max_seq_len: int = 64,
) -> str:
    model.eval()
    ids = [2] + sp.encode(prompt, out_type=int)
    x = torch.tensor([ids], dtype=torch.long)
    for _ in range(max_new_tokens):
        x_cond = x[:, -max_seq_len:]
        logits = model(x_cond)[:, -1, :] / max(temperature, 0.1)
        # Disallow <pad>, <unk>, <s>
        logits[:, 0:3] = -1e9
        vals, idxs = torch.topk(logits, k=min(top_k, logits.size(-1)))
        probs = F.softmax(vals, dim=-1)
        nxt_pos = torch.multinomial(probs, num_samples=1)
        nxt_id = int(idxs.gather(-1, nxt_pos).item())
        if nxt_id == 3:  # </s>
            break
        x = torch.cat([x, torch.tensor([[nxt_id]], dtype=torch.long)], dim=1)
    return sp.decode(x[0, 1:].tolist())


def train_neural_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    vocab_size: int,
    epochs: int,
    lr: float,
    logger,
) -> list[dict]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(train_loader)))
    history: list[dict] = []
    t_all = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        ep_loss = 0.0
        ep_toks = 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item()) * int(yb.numel())
            ep_toks += int(yb.numel())

        train_nll = ep_loss / max(1, ep_toks)
        val_nll, _ = evaluate_neural_lm(model, val_loader, vocab_size)
        val_ppl = math.exp(min(val_nll, 20.0))
        rec = {
            "epoch": ep,
            "train_loss": round(train_nll, 4),
            "val_loss": round(val_nll, 4),
            "val_ppl": round(val_ppl, 2),
            "epoch_sec": round(time.perf_counter() - t_ep, 2),
        }
        history.append(rec)
        logger.info(f"[{name}] Epoch {ep}/{epochs} | train_loss={rec['train_loss']} | val_loss={rec['val_loss']} | val_ppl={rec['val_ppl']} ({rec['epoch_sec']}s)")

    logger.info(f"[{name}] Finished training in {time.perf_counter() - t_all:.1f}s")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Step 11: Statistical & Neural Telugu Language Models.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    p2_paths = cfg["phase2"]["paths"]
    lm_cfg = cfg["phase2"]["language_models"]
    logger = setup_logger("11_phase2_language_models", resolve_path(p2_paths["logs_dir"]) / "11_language_models.log")

    seed = int(cfg["phase2"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    splits_dir = resolve_path(p2_paths["splits_dir"])
    models_dir = resolve_path(p2_paths["models_dir"])
    sp = spm.SentencePieceProcessor(model_file=str(models_dir / "spm_te_unigram.model"))
    vocab_size = sp.get_piece_size()

    # Load encoded splits
    trigram_train_n = int(lm_cfg["max_train_sentences"])
    neural_train_n = min(45000, trigram_train_n)
    val_n = int(lm_cfg["max_val_sentences"])
    test_n = int(lm_cfg["max_test_sentences"])

    logger.info("Encoding Train/Val/Test sentences with SentencePiece 16k ...")
    train_seqs_all, _ = encode_corpus_lines(splits_dir / "train.txt", sp, trigram_train_n)
    val_seqs, val_chars = encode_corpus_lines(splits_dir / "val.txt", sp, val_n)
    test_seqs, test_chars = encode_corpus_lines(splits_dir / "test.txt", sp, test_n)

    # 1. Interpolated Trigram LM
    t0 = time.perf_counter()
    logger.info(f"Fitting Interpolated Trigram LM on {len(train_seqs_all):,} sentences ...")
    trigram = InterpolatedTrigramLM(vocab_size=vocab_size)
    trigram.fit(train_seqs_all)
    best_lambdas = trigram.tune_lambdas(val_seqs)
    tri_val_nll, _ = trigram.evaluate_nll(val_seqs)
    tri_test_nll, tri_test_toks = trigram.evaluate_nll(test_seqs)
    tri_time = round(time.perf_counter() - t0, 2)
    with (models_dir / "trigram_lm.pkl").open("wb") as f:
        pickle.dump(trigram, f)
    logger.info(f"[Trigram] lambdas={best_lambdas} | test_ppl={math.exp(tri_test_nll):.2f} ({tri_time}s)")

    # Pack sequences for PyTorch LMs (seq_len=48, batch_size=64 fits cleanly in RAM with zero swap)
    seq_len = int(lm_cfg.get("max_seq_len", 48))
    batch_size = int(lm_cfg["batch_size"])
    train_ds = pack_sequences(train_seqs_all[:neural_train_n], seq_len)
    val_ds = pack_sequences(val_seqs, seq_len)
    test_ds = pack_sequences(test_seqs, seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    logger.info(f"Packed dense blocks (seq_len={seq_len}): train={len(train_ds):,}, val={len(val_ds):,}, test={len(test_ds):,}")

    # 2. PyTorch 2-Layer LSTM LM
    lstm_cfg = lm_cfg["lstm"]
    lstm_model = LSTMLanguageModel(
        vocab_size=vocab_size,
        embed_dim=int(lstm_cfg["embed_dim"]),
        hidden_dim=int(lstm_cfg["hidden_dim"]),
        num_layers=int(lstm_cfg["num_layers"]),
        dropout=float(lstm_cfg["dropout"]),
    )
    lstm_params = sum(p.numel() for p in lstm_model.parameters())
    t0 = time.perf_counter()
    lstm_hist = train_neural_model(
        "LSTM-LM", lstm_model, train_loader, val_loader, vocab_size,
        epochs=int(lstm_cfg["epochs"]), lr=float(lstm_cfg["lr"]), logger=logger,
    )
    lstm_time = round(time.perf_counter() - t0, 2)
    lstm_test_nll, lstm_test_toks = evaluate_neural_lm(lstm_model, test_loader, vocab_size)
    torch.save(
        {"state_dict": lstm_model.state_dict(), "config": {"vocab_size": vocab_size, **lstm_cfg}},
        models_dir / "lstm_lm.pt",
    )

    # 3. PyTorch Mini-GPT Causal Transformer LM
    gpt_cfg = lm_cfg["transformer"]
    gpt_model = MiniGPTLanguageModel(
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        d_model=160,
        n_heads=4,
        n_layers=3,
        d_ff=480,
        dropout=float(gpt_cfg["dropout"]),
    )
    gpt_params = sum(p.numel() for p in gpt_model.parameters())
    t0 = time.perf_counter()
    gpt_hist = train_neural_model(
        "MiniGPT-LM", gpt_model, train_loader, val_loader, vocab_size,
        epochs=int(gpt_cfg["epochs"]), lr=float(gpt_cfg["lr"]), logger=logger,
    )
    gpt_time = round(time.perf_counter() - t0, 2)
    gpt_test_nll, gpt_test_toks = evaluate_neural_lm(gpt_model, test_loader, vocab_size)
    torch.save(
        {
            "state_dict": gpt_model.state_dict(),
            "config": {"vocab_size": vocab_size, "max_seq_len": seq_len, "d_model": 160, "n_heads": 4, "n_layers": 3, "d_ff": 480, "dropout": float(gpt_cfg["dropout"])},
        },
        models_dir / "minigpt_lm.pt",
    )

    def make_metrics(name: str, params: int, train_sents: int, train_sec: float, test_nll: float, test_toks: int) -> dict:
        ppl = math.exp(min(test_nll, 20.0))
        bpt = test_nll / math.log(2.0)
        bpc = (test_nll * test_toks) / (max(1, test_chars) * math.log(2.0))
        return {
            "model": name,
            "parameters": params,
            "train_sentences": train_sents,
            "train_time_sec": train_sec,
            "test_nll": round(test_nll, 4),
            "test_perplexity": round(ppl, 2),
            "bits_per_subword": round(bpt, 3),
            "bits_per_char": round(bpc, 3),
        }

    # Qualitative Telugu Text Generation Comparison
    prompts = lm_cfg["generation_prompts"]
    generations = []
    for p in prompts:
        p_ids = sp.encode(p, out_type=int)
        tri_gen = sp.decode(trigram.generate(p_ids, max_new_tokens=22, seed=seed))
        lstm_gen = generate_neural_text(lstm_model, sp, p, max_new_tokens=22, max_seq_len=seq_len)
        gpt_gen = generate_neural_text(gpt_model, sp, p, max_new_tokens=22, max_seq_len=seq_len)
        generations.append({
            "prompt": p,
            "trigram": tri_gen,
            "lstm": lstm_gen,
            "minigpt": gpt_gen,
        })

    summary = {
        "evaluation_setup": {
            "tokenizer": "SentencePiece Unigram (16k)",
            "seq_len": seq_len,
            "val_sentences": len(val_seqs),
            "test_sentences": len(test_seqs),
            "test_chars": test_chars,
        },
        "trigram_lambdas": list(best_lambdas),
        "comparison": [
            make_metrics("Interpolated Trigram (Backoff)", len(trigram.trigram) + len(trigram.bigram), len(train_seqs_all), tri_time, tri_test_nll, tri_test_toks),
            make_metrics("2-Layer LSTM (Weight-Tied)", lstm_params, neural_train_n, lstm_time, lstm_test_nll, lstm_test_toks),
            make_metrics("Mini-GPT Causal Transformer (3L-4H)", gpt_params, neural_train_n, gpt_time, gpt_test_nll, gpt_test_toks),
        ],
        "training_curves": {
            "lstm": lstm_hist,
            "minigpt": gpt_hist,
        },
        "generations": generations,
    }
    out_path = resolve_path(p2_paths["metrics_dir"]) / "lm_summary.json"
    save_json(summary, out_path)
    logger.info(f"Saved Language Modeling benchmark to {out_path}")


if __name__ == "__main__":
    main()
