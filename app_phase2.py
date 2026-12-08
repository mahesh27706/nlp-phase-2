"""Live Interactive FastAPI Workbench for NLP Phase 2 Telugu Models.

Run with:
    python app_phase2.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import importlib.util
import pickle
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import regex
import sentencepiece as spm
import torch
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from gensim.models import FastText, KeyedVectors
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import load_config, resolve_path


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lm_mod = _load_mod("p2_lm", "scripts/11_phase2_language_models.py")
ner_mod = _load_mod("p2_ner", "scripts/12_phase2_ner.py")

STATE: dict = {}


class _TrigramUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if name == "InterpolatedTrigramLM":
            return lm_mod.InterpolatedTrigramLM
        return super().find_class(module, name)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = load_config()
    models_dir = resolve_path(cfg["phase2"]["paths"]["models_dir"])

    sp = spm.SentencePieceProcessor(model_file=str(models_dir / "spm_te_unigram.model"))
    sg_kv = KeyedVectors.load(str(models_dir / "w2v_skipgram.kv"), mmap="r")
    ft_model = FastText.load(str(models_dir / "fasttext_sg.model"))

    with (models_dir / "trigram_lm.pkl").open("rb") as f:
        trigram = _TrigramUnpickler(f).load()

    lstm_ckpt = torch.load(models_dir / "lstm_lm.pt", map_location="cpu", weights_only=False)
    lc = lstm_ckpt["config"]
    lstm_model = lm_mod.LSTMLanguageModel(
        vocab_size=int(lc["vocab_size"]),
        embed_dim=int(lc["embed_dim"]),
        hidden_dim=int(lc["hidden_dim"]),
        num_layers=int(lc["num_layers"]),
        dropout=0.0,
    )
    lstm_model.load_state_dict(lstm_ckpt["state_dict"])
    lstm_model.eval()

    gpt_ckpt = torch.load(models_dir / "minigpt_lm.pt", map_location="cpu", weights_only=False)
    gc = gpt_ckpt["config"]
    gpt_model = lm_mod.MiniGPTLanguageModel(
        vocab_size=int(gc["vocab_size"]),
        max_seq_len=int(gc["max_seq_len"]),
        d_model=int(gc["d_model"]),
        n_heads=int(gc["n_heads"]),
        n_layers=int(gc["n_layers"]),
        d_ff=int(gc["d_ff"]),
        dropout=0.0,
    )
    gpt_model.load_state_dict(gpt_ckpt["state_dict"])
    gpt_model.eval()

    ner_ckpt = torch.load(models_dir / "bilstm_crf_ner.pt", map_location="cpu", weights_only=False)
    ner_model = ner_mod.BiLSTMCRF(
        vocab_size=len(ner_ckpt["word_to_id"]),
        char_vocab_size=len(ner_ckpt["char_to_id"]),
        word_dim=128,
        hidden_dim=int(ner_ckpt["hidden_dim"]),
    )
    ner_model.load_state_dict(ner_ckpt["state_dict"])
    ner_model.eval()

    STATE.update({
        "sp": sp,
        "sg_kv": sg_kv,
        "ft_kv": ft_model.wv,
        "trigram": trigram,
        "lstm": lstm_model,
        "minigpt": gpt_model,
        "gpt_seq_len": int(gc["max_seq_len"]),
        "ner_model": ner_model,
        "word_to_id": ner_ckpt["word_to_id"],
        "char_to_id": ner_ckpt["char_to_id"],
        "id_to_tag": ner_ckpt["id_to_tag"],
    })
    yield
    STATE.clear()


app = FastAPI(title="Telugu NLP Phase-2 Live Workbench", lifespan=lifespan)


class TextQuery(BaseModel):
    text: str
    top_k: int = 8
    max_tokens: int = 24
    temperature: float = 0.85


class AnalogyQuery(BaseModel):
    a: str
    b: str
    c: str
    top_k: int = 5


@app.post("/api/tokenize")
def api_tokenize(q: TextQuery):
    sp = STATE["sp"]
    return {
        "text": q.text,
        "whitespace_words": q.text.split(),
        "aksharas": regex.findall(r"\X", q.text),
        "sentencepiece_16k": sp.encode(q.text, out_type=str),
    }


@app.post("/api/neighbors")
def api_neighbors(q: TextQuery):
    w = q.text.strip()
    sg = STATE["sg_kv"]
    ft = STATE["ft_kv"]
    sg_res = [{"word": nw, "score": round(float(s), 4)} for nw, s in sg.most_similar(w, topn=q.top_k)] if w in sg else None
    ft_res = [{"word": nw, "score": round(float(s), 4)} for nw, s in ft.most_similar(w, topn=q.top_k)]
    return {"query": w, "word2vec_in_vocab": w in sg, "word2vec": sg_res, "fasttext": ft_res}


@app.post("/api/analogy")
def api_analogy(q: AnalogyQuery):
    ft = STATE["ft_kv"]
    res = [{"word": nw, "score": round(float(s), 4)} for nw, s in ft.most_similar(positive=[q.b.strip(), q.c.strip()], negative=[q.a.strip()], topn=q.top_k)]
    return {"query": f"{q.a} : {q.b} :: {q.c} : ?", "results": res}


@app.post("/api/generate")
def api_generate(q: TextQuery):
    sp = STATE["sp"]
    p_ids = sp.encode(q.text.strip(), out_type=int)
    tri_out = sp.decode(STATE["trigram"].generate(p_ids, max_new_tokens=q.max_tokens, temperature=q.temperature))
    lstm_out = lm_mod.generate_neural_text(STATE["lstm"], sp, q.text.strip(), max_new_tokens=q.max_tokens, temperature=q.temperature, max_seq_len=STATE["gpt_seq_len"])
    gpt_out = lm_mod.generate_neural_text(STATE["minigpt"], sp, q.text.strip(), max_new_tokens=q.max_tokens, temperature=q.temperature, max_seq_len=STATE["gpt_seq_len"])
    return {"prompt": q.text.strip(), "trigram": tri_out, "lstm": lstm_out, "minigpt": gpt_out}


@app.post("/api/ner")
def api_ner(q: TextQuery):
    toks = regex.findall(r"[\p{L}\p{M}\p{N}]+|[^\s\p{L}\p{M}\p{N}]", q.text)
    if not toks:
        return {"tokens": [], "tags": [], "entities": []}
    w2id = STATE["word_to_id"]
    c2id = STATE["char_to_id"]
    id2tag = STATE["id_to_tag"]
    w_ids = torch.tensor([[w2id.get(t, 1) for t in toks]], dtype=torch.long)
    max_w = max(max(len(t) for t in toks), 3)
    c_ids = torch.zeros((1, len(toks), max_w), dtype=torch.long)
    for i, t in enumerate(toks):
        for j, ch in enumerate(t[:max_w]):
            c_ids[0, i, j] = c2id.get(ch, 1)
    mask = torch.ones((1, len(toks)), dtype=torch.bool)
    pred_ids = STATE["ner_model"].predict(w_ids, c_ids, mask)[0]
    tags = [id2tag[i] for i in pred_ids]
    spans = ner_mod.extract_entity_spans(tags)
    entities = [{"text": " ".join(toks[s:e]), "type": et} for et, s, e in spans]
    return {"tokens": toks, "tags": tags, "entities": entities}


WORKBENCH_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Telugu NLP Phase-2 Live Model Workbench</title>
  <style>
    body { font-family: "Segoe UI", system-ui, sans-serif; margin: 0; background: #f1f5f9; color: #0f172a; }
    header { background: #0f4c42; color: #fff; padding: 18px 28px; }
    header h1 { margin: 0; font-size: 20px; }
    header p { margin: 4px 0 0; opacity: 0.85; font-size: 13px; }
    .grid { max-width: 1180px; margin: 24px auto; padding: 0 18px; display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; }
    .card { background: #fff; border: 1px solid #cbd5e1; border-radius: 12px; padding: 18px 20px; box-shadow: 0 4px 16px rgba(15,23,42,0.05); }
    .card h2 { margin-top: 0; font-size: 16px; color: #0f4c42; }
    textarea, input { width: 100%; padding: 9px 11px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14px; box-sizing: border-box; }
    button { margin-top: 10px; background: #0d9488; color: #fff; border: none; border-radius: 8px; padding: 8px 16px; font-weight: 600; cursor: pointer; }
    button:hover { background: #0f766e; }
    .out { margin-top: 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; font-size: 14px; min-height: 54px; }
    .chip { display: inline-block; padding: 3px 8px; border-radius: 6px; margin: 2px; font-size: 13px; }
    .PER { background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
    .LOC { background: #ccfbf1; color: #115e59; border: 1px solid #5eead4; }
    .ORG { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    .O { background: #f1f5f9; color: #334155; }
    .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
  </style>
</head>
<body>
  <header>
    <h1>Telugu NLP Phase-2 — Live Model Inference Workbench</h1>
    <p>Running live: SentencePiece 16k • Word2Vec vs. FastText • Trigram vs. LSTM vs. Mini-GPT • BiLSTM-CRF NER</p>
  </header>
  <div class="grid">
    <div class="card">
      <h2>1. Live Telugu Named Entity Recognition (BiLSTM-CRF)</h2>
      <textarea id="ner_in" rows="2">ముఖ్యమంత్రి రేవంత్ రెడ్డి హైదరాబాద్ లోని సచివాలయంలో ఇస్రో శాస్త్రవేత్తలతో సమావేశమయ్యారు.</textarea>
      <button onclick="runNER()">Extract Entities (PER / LOC / ORG)</button>
      <div id="ner_out" class="out"></div>
    </div>
    <div class="card">
      <h2>2. Live Telugu Text Generation (Trigram vs. LSTM vs. Mini-GPT)</h2>
      <input id="gen_in" value="తెలంగాణ రాష్ట్రంలో" />
      <button onclick="runGen()">Generate Continuations</button>
      <div id="gen_out" class="out"></div>
    </div>
    <div class="card">
      <h2>3. Word2Vec vs. FastText Nearest Neighbors (Try OOV Words!)</h2>
      <input id="emb_in" value="మార్చలేరు" />
      <button onclick="runEmb()">Query Embeddings</button>
      <div id="emb_out" class="out"></div>
    </div>
    <div class="card">
      <h2>4. Telugu Word Analogy Solver (a : b :: c : ?) &amp; Subwords</h2>
      <div class="row3">
        <input id="an_a" value="హైదరాబాద్" />
        <input id="an_b" value="తెలంగాణ" />
        <input id="an_c" value="చెన్నై" />
      </div>
      <button onclick="runAnalogy()">Solve Analogy &amp; Tokenize</button>
      <div id="an_out" class="out"></div>
    </div>
  </div>
  <script>
    async function post(url, body) {
      const r = await fetch(url, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
      return r.json();
    }
    async function runNER() {
      const d = await post('/api/ner', { text: document.getElementById('ner_in').value });
      const html = d.tokens.map((t, i) => {
        const tg = d.tags[i];
        const cls = tg === 'O' ? 'O' : tg.slice(2);
        return `<span class="chip ${cls}">${t}${tg !== 'O' ? ' <b>['+tg+']</b>' : ''}</span>`;
      }).join(' ');
      document.getElementById('ner_out').innerHTML = html;
    }
    async function runGen() {
      const d = await post('/api/generate', { text: document.getElementById('gen_in').value });
      document.getElementById('gen_out').innerHTML =
        `<div><b>Trigram:</b> ${d.trigram}</div><div><b>LSTM:</b> ${d.lstm}</div><div><b>Mini-GPT:</b> ${d.minigpt}</div>`;
    }
    async function runEmb() {
      const d = await post('/api/neighbors', { text: document.getElementById('emb_in').value });
      const w2v = d.word2vec ? d.word2vec.map(x => `${x.word} (${x.score})`).join(', ') : '<span style="color:#b91c1c">OOV (No Vector in Word2Vec)</span>';
      const ft = d.fasttext.map(x => `${x.word} (${x.score})`).join(', ');
      document.getElementById('emb_out').innerHTML = `<div><b>Word2Vec:</b> ${w2v}</div><div><b>FastText:</b> ${ft}</div>`;
    }
    async function runAnalogy() {
      const a = document.getElementById('an_a').value, b = document.getElementById('an_b').value, c = document.getElementById('an_c').value;
      const d = await post('/api/analogy', { a, b, c });
      const tk = await post('/api/tokenize', { text: `${a} ${b} ${c}` });
      document.getElementById('an_out').innerHTML =
        `<div><b>${d.query}</b> &rarr; ${d.results.map(x => `${x.word} (${x.score})`).join(', ')}</div>` +
        `<div><b>SentencePiece 16k:</b> ${tk.sentencepiece_16k.join(' | ')}</div>`;
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return WORKBENCH_HTML


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
