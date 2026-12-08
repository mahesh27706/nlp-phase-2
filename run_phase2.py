"""Master End-to-End Orchestrator for NLP Phase 2 (Tokenizers, Embeddings, LMs, NER, Plots & Report)."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, load_config, resolve_path, save_json, setup_logger


def run_step(label: str, cmd: list[str], logger) -> float:
    logger.info(f"--- Starting: {label} ---")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {proc.returncode}")
    logger.info(f"Completed: {label} in {elapsed:.1f}s")
    return elapsed


def run_unit_tests(cfg: dict, logger) -> dict:
    p2_paths = cfg["phase2"]["paths"]
    logger.info("--- Starting: Unit Tests (pytest tests/) ---")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = time.perf_counter() - t0
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    (resolve_path(p2_paths["logs_dir"]) / "pytest.log").write_text(output, encoding="utf-8")

    passed_m = re.search(r"(\d+)\s+passed", output)
    failed_m = re.search(r"(\d+)\s+failed", output)
    passed = int(passed_m.group(1)) if passed_m else 0
    failed = int(failed_m.group(1)) if failed_m else 0
    summary_line = output.strip().splitlines()[-1] if output.strip() else ""

    res = {
        "passed": passed,
        "failed": failed,
        "total": passed + failed,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "summary": summary_line,
    }
    save_json(res, resolve_path(p2_paths["metrics_dir"]) / "test_results.json")
    if proc.returncode != 0:
        logger.error(output)
        raise RuntimeError(f"Unit tests failed! ({summary_line})")
    logger.info(f"Unit tests passed: {passed}/{passed + failed} in {elapsed:.1f}s")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NLP Phase-2 Pipeline End-to-End.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    parser.add_argument("--report-only", action="store_true", help="Only regenerate plots and reports from saved metrics.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    p2_paths = cfg["phase2"]["paths"]
    logger = setup_logger("run_phase2", resolve_path(p2_paths["logs_dir"]) / "phase2_master.log")

    py = sys.executable
    cfg_args = ["--config", args.config] if args.config else []

    t_start = time.perf_counter()
    run_unit_tests(cfg, logger)

    steps = []
    if not args.report_only:
        steps.extend([
            ("09. Splits & Subword Tokenizers", [py, "scripts/09_phase2_tokenizer_splits.py"] + cfg_args),
            ("10. Word2Vec & FastText Embeddings", [py, "scripts/10_phase2_embeddings.py"] + cfg_args),
            ("11. Language Models (Trigram, LSTM, Mini-GPT)", [py, "scripts/11_phase2_language_models.py"] + cfg_args),
            ("12. BiLSTM-CRF NER & Ablation", [py, "scripts/12_phase2_ner.py"] + cfg_args),
        ])
    steps.extend([
        ("13. Phase-2 300-DPI Visualizations", [py, "scripts/13_phase2_plots.py"] + cfg_args),
        ("14. Phase-2 Scientific Report & Explorer Bundle", [py, "scripts/14_phase2_report.py"]),
    ])

    for label, cmd in steps:
        run_step(label, cmd, logger)

    logger.info(f"=== PHASE-2 PIPELINE COMPLETE in {time.perf_counter() - t_start:.1f}s ===")
    logger.info(f"HTML Report: {resolve_path(p2_paths['report_html'])}")
    logger.info(f"PDF Report:  {resolve_path(p2_paths['report_pdf'])}")


if __name__ == "__main__":
    main()
