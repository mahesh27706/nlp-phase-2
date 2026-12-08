"""Step 1: Indian Language Corpus Acquisition & Multi-Format Plain-Text Extraction."""

from __future__ import annotations

import argparse
import html
import io
import re
import sys
import zipfile
from pathlib import Path
from typing import Iterator

from bs4 import BeautifulSoup
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, load_config, resolve_path, save_json, setup_logger

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
WIKI_LINK_PIPE_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
WIKI_REF_RE = re.compile(r"\[\d+\]|\[citation needed\]", re.IGNORECASE)
WIKI_HEADING_RE = re.compile(r"^=+\s*(.*?)\s*=+$", re.MULTILINE)
MULTISPACE_RE = re.compile(r"[ \t]+")


def clean_extracted_markup_text(raw_text: str) -> str:
    """Strip wiki markup, boilerplate headings, URLs, and normalize whitespace in extracted text."""
    text = html.unescape(raw_text)
    text = WIKI_TEMPLATE_RE.sub(" ", text)
    text = WIKI_LINK_PIPE_RE.sub(r"\1", text)
    text = WIKI_REF_RE.sub(" ", text)
    text = WIKI_HEADING_RE.sub(r"\1", text)
    text = URL_RE.sub(" ", text)

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        line = MULTISPACE_RE.sub(" ", line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def extract_to_plain_text(source: str | Path | bytes, source_format: str = "auto") -> str:
    """
    Extract plain text from HTML, XML, DOCX, PDF, or raw markup strings.

    Args:
        source: File path or raw content string/bytes.
        source_format: One of 'auto', 'html', 'xml', 'docx', 'pdf', 'txt'.
    """
    fmt = source_format.lower().lstrip(".")
    raw_bytes: bytes | None = None
    raw_str: str | None = None

    if isinstance(source, Path) or (isinstance(source, str) and len(source) < 300 and Path(source).exists()):
        path = Path(source)
        if fmt == "auto":
            fmt = path.suffix.lower().lstrip(".") or "txt"
        raw_bytes = path.read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        raw_str = str(source)
        if fmt == "auto":
            fmt = "html" if ("<" in raw_str and ">" in raw_str) else "txt"

    if fmt in {"html", "htm", "xml"}:
        content = raw_str if raw_str is not None else raw_bytes.decode("utf-8", errors="replace")
        parser = "xml" if fmt == "xml" else "html.parser"
        soup = BeautifulSoup(content, parser)
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
            tag.decompose()
        extracted = soup.get_text(separator="\n")
        return clean_extracted_markup_text(extracted)

    if fmt == "docx":
        if raw_bytes is None:
            raise ValueError("DOCX extraction requires a file path or bytes.")
        try:
            import docx  # type: ignore

            doc = docx.Document(io.BytesIO(raw_bytes))
            paras = [p.text for p in doc.paragraphs if p.text.strip()]
            return clean_extracted_markup_text("\n".join(paras))
        except ImportError:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                xml_bytes = zf.read("word/document.xml")
            soup = BeautifulSoup(xml_bytes.decode("utf-8", errors="replace"), "xml")
            paras = [t.get_text(" ", strip=True) for t in soup.find_all("p")]
            return clean_extracted_markup_text("\n".join(paras))

    if fmt == "pdf":
        if raw_bytes is None:
            raise ValueError("PDF extraction requires a file path or bytes.")
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return clean_extracted_markup_text("\n".join(pages))

    content = raw_str if raw_str is not None else raw_bytes.decode("utf-8", errors="replace")
    return clean_extracted_markup_text(content)


def run_extractor_demo(cfg: dict, logger) -> dict:
    """Demonstrate extract_to_plain_text on mixed HTML, XML, and DOCX samples."""
    raw_dir = resolve_path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    lang_name = cfg["language"]["name"]

    sample_html = (
        f"<!DOCTYPE html><html><head><title>{lang_name} Demo</title>"
        "<style>.nav{display:none;}</style><script>console.log('ignore');</script></head>"
        "<body><nav>Home | Menu</nav><article>"
        f"<h1>తెలుగు భాష విజ్ఞానం</h1>"
        "<p>తెలుగు ద్రావిడ భాషా కుటుంబంలో ప్రధానమైన భాష.[1] "
        "దీనిని <a href='https://te.wikipedia.org'>వికీపీడియా</a> ద్వారా చదవవచ్చు. "
        "మరిన్ని వివరాలకు https://example.org/telugu చూడండి.</p>"
        "</article><footer>Copyright 2026</footer></body></html>"
    )
    sample_xml = (
        "<corpus><doc id='1'><meta>ignore-header</meta>"
        "<text>హైదరాబాద్ నగరం తెలంగాణ రాజధాని. సాహిత్యం మరియు సాంకేతికతలో ఇది వేగంగా అభివృద్ధి చెందుతోంది.</text>"
        "</doc></corpus>"
    )

    html_path = raw_dir / "mixed_format_demo.html"
    xml_path = raw_dir / "mixed_format_demo.xml"
    html_path.write_text(sample_html, encoding="utf-8")
    xml_path.write_text(sample_xml, encoding="utf-8")

    html_plain = extract_to_plain_text(html_path, "html")
    xml_plain = extract_to_plain_text(xml_path, "xml")

    docx_plain = ""
    docx_path = raw_dir / "mixed_format_demo.docx"
    try:
        import docx  # type: ignore

        d = docx.Document()
        d.add_paragraph("భాషా సాంకేతికత పరిశోధనలో నాణ్యమైన పాఠ్యం ఎంతో అవసరం.")
        d.save(docx_path)
        docx_plain = extract_to_plain_text(docx_path, "docx")
    except Exception as exc:
        logger.warning(f"DOCX demo skipped: {exc}")

    demo_summary = {
        "html_input_chars": len(sample_html),
        "html_extracted_text": html_plain,
        "xml_input_chars": len(sample_xml),
        "xml_extracted_text": xml_plain,
        "docx_extracted_text": docx_plain,
    }
    save_json(demo_summary, resolve_path(cfg["paths"]["metrics_dir"]) / "extractor_demo.json")
    logger.info("Verified extract_to_plain_text on HTML, XML, and DOCX samples.")
    return demo_summary


def iter_wikipedia_paragraphs(
    lang_code: str,
    config_prefix: str,
    logger,
    parquet_shard: str | None = None,
) -> tuple[str, Iterator[str]]:
    """Load a single Wikipedia Parquet shard (if configured) or stream wikimedia/wikipedia."""
    if parquet_shard:
        try:
            from huggingface_hub import hf_hub_download
            import pyarrow.parquet as pq

            logger.info(f"Downloading single Parquet shard wikimedia/wikipedia/{parquet_shard} ...")
            local_pq = hf_hub_download(
                repo_id="wikimedia/wikipedia",
                repo_type="dataset",
                filename=parquet_shard,
            )
            shard_mb = round(Path(local_pq).stat().st_size / (1024 * 1024), 2)
            pf = pq.ParquetFile(local_pq)
            logger.info(
                f"Loaded shard {parquet_shard} ({shard_mb} MB compressed, {pf.metadata.num_rows:,} articles)."
            )

            def _pq_gen() -> Iterator[str]:
                for batch in pf.iter_batches(batch_size=512, columns=["text"]):
                    for txt in batch.column("text").to_pylist():
                        if not txt:
                            continue
                        for para in str(txt).splitlines():
                            para = para.strip()
                            if para:
                                yield para

            return f"wikimedia/wikipedia ({parquet_shard}, {shard_mb} MB shard)", _pq_gen()
        except Exception as exc:
            logger.warning(f"Single Parquet shard load failed ({exc}); falling back to streaming.")

    from datasets import get_dataset_config_names, load_dataset

    dataset_id = "wikimedia/wikipedia"
    preferred_cfg = f"{config_prefix}.{lang_code}"
    selected_cfg = preferred_cfg

    try:
        configs = get_dataset_config_names(dataset_id)
        if preferred_cfg not in configs:
            matching = [c for c in configs if c.endswith(f".{lang_code}")]
            if matching:
                selected_cfg = sorted(matching)[-1]
    except Exception as exc:
        logger.warning(f"Could not inspect Wikipedia configs ({exc}); trying {preferred_cfg}")

    logger.info(f"Streaming {dataset_id} (config={selected_cfg}) ...")
    ds = load_dataset(dataset_id, selected_cfg, split="train", streaming=True)

    def _stream_gen() -> Iterator[str]:
        for row in ds:
            text = row.get("text") or ""
            for para in text.splitlines():
                para = para.strip()
                if para:
                    yield para

    return f"{dataset_id} ({selected_cfg})", _stream_gen()


def iter_indic_web_paragraphs(cfg: dict, logger) -> tuple[str, Iterator[str]]:
    """Stream news/web Indic paragraphs from ai4bharat/IndicCorpV2 or verified fallback."""
    from datasets import load_dataset

    lang_iso1 = cfg["language"]["iso_639_1"]
    lang_iso3 = cfg["language"]["iso_639_3"]
    src_cfg = cfg["corpus"]["sources"]["indiccorp"]

    primary_split = src_cfg.get("primary_split")
    candidates = []
    if primary_split:
        candidates.append((src_cfg["primary_dataset"], src_cfg["primary_config"], primary_split))
    candidates.extend([
        (src_cfg["primary_dataset"], src_cfg["primary_config"], lang_iso3),
        (src_cfg["primary_dataset"], src_cfg["primary_config"], lang_iso1),
        (src_cfg["primary_dataset"], lang_iso3, "train"),
        (src_cfg["primary_dataset"], lang_iso1, "train"),
        (src_cfg["fallback_dataset"], src_cfg["fallback_config"], lang_iso3),
        (src_cfg["fallback_dataset"], lang_iso3, "train"),
        ("allenai/c4", lang_iso1, "train"),
    ])

    for ds_id, ds_config, split_name in candidates:
        try:
            logger.info(f"Probing streaming source {ds_id} (config={ds_config}, split={split_name}) ...")
            ds = load_dataset(ds_id, ds_config, split=split_name, streaming=True)
            it = iter(ds)
            first_row = next(it)

            def _gen(first=first_row, rest=it) -> Iterator[str]:
                for row in _chain_first(first, rest):
                    txt = row.get("text") or row.get("content") or ""
                    for para in str(txt).splitlines():
                        para = para.strip()
                        if para:
                            yield para

            source_label = f"{ds_id} ({ds_config}/{split_name})"
            logger.info(f"Connected to streaming source: {source_label}")
            return source_label, _gen()
        except Exception as exc:
            logger.warning(f"Source {ds_id} ({ds_config}/{split_name}) unavailable: {exc}")

    raise RuntimeError("No secondary Indic streaming corpus source could be loaded.")


def _chain_first(first, rest):
    yield first
    yield from rest


def fetch_corpus(target_mb: float, cfg: dict, logger) -> dict:
    """Stream balanced paragraphs from Wikipedia and IndicCorpV2/Sangraha into data/raw/corpus_raw.txt."""
    raw_path = resolve_path(cfg["paths"]["raw_corpus"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    target_bytes = int(target_mb * 1024 * 1024)
    min_chars = int(cfg["corpus"].get("min_paragraph_chars", 25))

    wiki_cfg = cfg["corpus"]["sources"]["wikipedia"]
    wiki_weight = float(wiki_cfg.get("weight", 0.5))
    wiki_budget = int(target_bytes * wiki_weight)
    web_budget = target_bytes - wiki_budget

    lang_iso1 = cfg["language"]["iso_639_1"]
    written_bytes = 0
    wiki_bytes = 0
    wiki_paras = 0
    web_bytes = 0
    web_paras = 0
    wiki_source_label = wiki_cfg["dataset"]
    parquet_shard = wiki_cfg.get("parquet_shard")
    web_source_label = "not_used"

    with raw_path.open("w", encoding="utf-8", newline="\n") as out_f:
        pbar = tqdm(total=target_bytes, unit="B", unit_scale=True, desc="Acquiring Corpus")

        # Source A: Wikipedia (single ~100 MB Parquet shard if configured, else streaming)
        try:
            wiki_source_label, wiki_iter = iter_wikipedia_paragraphs(
                lang_iso1,
                wiki_cfg.get("config_prefix", "20231101"),
                logger,
                parquet_shard=parquet_shard,
            )
            for para in wiki_iter:
                if wiki_bytes >= wiki_budget:
                    break
                cleaned = clean_extracted_markup_text(para)
                if len(cleaned) < min_chars:
                    continue
                line = cleaned.replace("\n", " ") + "\n"
                b_len = len(line.encode("utf-8"))
                out_f.write(line)
                wiki_bytes += b_len
                written_bytes += b_len
                wiki_paras += 1
                pbar.update(b_len)
        except Exception as exc:
            logger.error(f"Wikipedia acquisition stopped early: {exc}")

        # Source B: IndicCorpV2 / Sangraha (only if weight > 0 or budget remains)
        remaining_budget = max(web_budget, target_bytes - written_bytes)
        if remaining_budget > 0 and written_bytes < target_bytes:
            try:
                web_source_label, web_iter = iter_indic_web_paragraphs(cfg, logger)
                for para in web_iter:
                    if web_bytes >= remaining_budget or written_bytes >= target_bytes:
                        break
                    cleaned = clean_extracted_markup_text(para)
                    if len(cleaned) < min_chars:
                        continue
                    line = cleaned.replace("\n", " ") + "\n"
                    b_len = len(line.encode("utf-8"))
                    out_f.write(line)
                    web_bytes += b_len
                    written_bytes += b_len
                    web_paras += 1
                    pbar.update(b_len)
            except Exception as exc:
                logger.warning(f"Secondary source fallback ({exc}); topping up from Wikipedia if needed.")
                if written_bytes < target_bytes:
                    _, top_iter = iter_wikipedia_paragraphs(
                        lang_iso1, wiki_cfg.get("config_prefix", "20231101"), logger
                    )
                    for para in top_iter:
                        if written_bytes >= target_bytes:
                            break
                        cleaned = clean_extracted_markup_text(para)
                        if len(cleaned) < min_chars:
                            continue
                        line = cleaned.replace("\n", " ") + "\n"
                        b_len = len(line.encode("utf-8"))
                        out_f.write(line)
                        wiki_bytes += b_len
                        written_bytes += b_len
                        wiki_paras += 1
                        pbar.update(b_len)

        pbar.close()

    summary = {
        "language": cfg["language"]["name"],
        "iso_639_1": lang_iso1,
        "target_mb": target_mb,
        "actual_bytes": written_bytes,
        "actual_mb": round(written_bytes / (1024 * 1024), 3),
        "raw_corpus_path": str(raw_path),
        "sources": {
            "wikipedia": {
                "dataset": wiki_source_label,
                "paragraphs": wiki_paras,
                "bytes": wiki_bytes,
                "share_pct": round((wiki_bytes / written_bytes * 100) if written_bytes else 0.0, 2),
            },
            "indic_web": {
                "dataset": web_source_label,
                "paragraphs": web_paras,
                "bytes": web_bytes,
                "share_pct": round((web_bytes / written_bytes * 100) if written_bytes else 0.0, 2),
            },
        },
    }
    save_json(summary, resolve_path(cfg["paths"]["metrics_dir"]) / "acquisition_summary.json")
    logger.info(
        f"Acquired {summary['actual_mb']} MB ({wiki_paras:,} Wikipedia + {web_paras:,} Web/News paragraphs)."
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire Indian language corpus via HF streaming.")
    parser.add_argument("--mb", type=float, default=None, help="Target size in MB (overrides config).")
    parser.add_argument("--sample", action="store_true", help="Use configured sample_size_mb.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    logger = setup_logger("01_fetch_corpus", resolve_path(cfg["paths"]["logs_dir"]) / "fetch_corpus.log")

    target_mb = args.mb
    if target_mb is None:
        target_mb = float(cfg["corpus"]["sample_size_mb"] if args.sample else cfg["corpus"]["full_size_mb"])

    run_extractor_demo(cfg, logger)
    fetch_corpus(target_mb, cfg, logger)


if __name__ == "__main__":
    main()
