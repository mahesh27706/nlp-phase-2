# NLP Experiential Learning Project — Phase 1

**Indian Language Corpus Acquisition, Cleaning, Segmentation, and Statistical Linguistic Analysis**

Configured by default for **Telugu (`te`, Unicode `U+0C00–U+0C7F`)**, and completely parameterized via [`config.yaml`](config.yaml) so any Indian language (Kannada, Hindi, Tamil, Malayalam, etc.) can be run without modifying code.

---

## Repository Layout

```text
nlp-el-phase1/
├── config.yaml                      # Central language, corpus, cleaning, font & team config
├── requirements.txt
├── run_pipeline.py                  # Master orchestrator (--sample / --full / --skip-fetch)
├── scripts/
│   ├── common.py                    # Shared config, Unicode bounds, logger, Noto font fetcher
│   ├── 01_fetch_corpus.py           # HF streaming (Wikipedia + IndicCorpV2/Sangraha) + HTML/XML/DOCX/PDF extractor
│   ├── 02_standardize_encoding.sh   # Unix file / iconv / dos2unix check & conversion
│   ├── 02_standardize_fallback.py   # Cross-platform wrapper invoking bash + Python fallback
│   ├── 03_type_token_coverage.py    # Reusable Type-Token & Vocabulary Coverage engine
│   ├── 04_diagnose_noise.py         # Automated anomaly audit (noise_audit.json)
│   ├── 05_clean_corpus.py           # Iterative NFC normalization, noise removal & raw-vs-clean comparison
│   ├── 06_sentence_segmenter.py     # Rule-based Indic paragraph-to-sentence segmenter
│   ├── 07_length_analysis_plots.py  # Code-point vs Akshara stats & six 300-DPI PNG charts
│   └── 08_generate_report.py        # Builds Phase1_Final_Report.md and self-contained .html
├── tests/
│   ├── test_cleaner.py
│   └── test_segmenter.py
├── notebooks/
│   └── exploration_demo.ipynb       # Faculty demo notebook
├── data/
│   ├── raw/                         # corpus_raw.txt + format extraction & UTF-16 demos
│   ├── standardized/                # corpus_utf8_lf.txt (verified UTF-8, LF-only)
│   ├── cleaned/                     # corpus_clean_paragraphs.txt
│   └── final/                       # corpus_sentences_clean.txt (Phase-2 ready, 1 sentence/line)
├── outputs/
│   ├── metrics/                     # JSON & CSV frequency, coverage, noise & comparison artifacts
│   ├── logs/                        # encoding_verification.log, pytest.log, stage logs
│   └── plots/                       # 300-DPI PNG charts (Noto Sans Telugu rendered)
└── report/
    ├── Phase1_Final_Report.md
    └── Phase1_Final_Report.html
```

---

## Setup & Quick Start

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On Linux/macOS/WSL: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)*

### 2. Update Team Details (Optional Before Final Submission)
Edit `project.team_members` in `config.yaml` with your 4 team member names and USNs.

### 3. Run Unit Tests
```powershell
pytest tests/ -v
```

### 4. Run Sample Verification Pipeline (5 MB)
```powershell
python run_pipeline.py --sample
```

### 5. Run Full Target Corpus Pipeline (50 MB)
```powershell
python run_pipeline.py --full
```

If you already acquired `data/raw/corpus_raw.txt` and want to re-run cleaning, segmentation, plotting, and reporting only:
```powershell
python run_pipeline.py --full --skip-fetch
```

---

## Exporting the Final Report to PDF

1. Open `report/Phase1_Final_Report.html` in Google Chrome, Microsoft Edge, or Firefox (all 6 plots are embedded directly inside the HTML).
2. Press `Ctrl+P` (or `Cmd+P`), set Destination to **Save as PDF**, enable **Background graphics**, and save as `Phase1_Final_Report.pdf`.

---

## Notes on Unix Tools (`file`, `iconv`, `dos2unix`)
- On Windows, `scripts/02_standardize_fallback.py` automatically detects Git Bash (`C:\Program Files\Git\bin\bash.exe` and `usr\bin\{file,iconv,dos2unix}.exe`) or WSL to execute `scripts/02_standardize_encoding.sh` directly and capture authentic terminal outputs in `outputs/logs/encoding_verification.log`.
- If running inside Ubuntu/WSL, `02_standardize_encoding.sh` uses native Linux `file`, `iconv`, and `dos2unix` directly.
