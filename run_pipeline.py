"""Master End-to-End Pipeline Orchestrator for NLP Phase 1."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, load_config, resolve_path, save_json, setup_logger


def run_step(label: str, cmd: list[str], logger) -> float:
    """Execute a subprocess pipeline step and fail fast on non-zero exit."""
    logger.info(f"--- Starting: {label} ---")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {proc.returncode}")
    logger.info(f"Completed: {label} in {elapsed:.1f}s")
    return elapsed


def run_unit_tests(cfg: dict, logger) -> dict:
    """Run pytest suite and persist structured pass/fail summary for the final report."""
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
    (resolve_path(cfg["paths"]["logs_dir"]) / "pytest.log").write_text(output, encoding="utf-8")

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
    save_json(res, resolve_path(cfg["paths"]["metrics_dir"]) / "test_results.json")
    if proc.returncode != 0:
        logger.error(output)
        raise RuntimeError(f"Unit tests failed! ({summary_line})")
    logger.info(f"Unit tests passed: {passed}/{passed + failed} in {elapsed:.1f}s")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NLP Phase-1 Pipeline End-to-End.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--sample", action="store_true", help="Fast sample run (configured sample_size_mb).")
    mode_group.add_argument("--full", action="store_true", help="Full corpus run (configured full_size_mb).")
    parser.add_argument("--skip-fetch", action="store_true", help="Reuse existing data/raw/corpus_raw.txt.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    logger = setup_logger("run_pipeline", resolve_path(cfg["paths"]["logs_dir"]) / "pipeline_master.log")

    is_sample = args.sample or not args.full
    mode_label = "SAMPLE" if is_sample else "FULL"
    target_mb = cfg["corpus"]["sample_size_mb"] if is_sample else cfg["corpus"]["full_size_mb"]
    logger.info(
        f"Starting {mode_label} Phase-1 Pipeline for {cfg['language']['name']} ({cfg['language']['iso_639_1']}), target={target_mb} MB"
    )

    py = sys.executable
    cfg_args = ["--config", args.config] if args.config else []

    steps: list[tuple[str, list[str]]] = []
    if not args.skip_fetch:
        fetch_flag = "--sample" if is_sample else "--mb"
        fetch_cmd = [py, "scripts/01_fetch_corpus.py"] + (["--sample"] if is_sample else ["--mb", str(target_mb)]) + cfg_args
        steps.append(("01. Corpus Acquisition & Extraction", fetch_cmd))

    steps.extend(
        [
            ("02. Encoding & LF Standardization", [py, "scripts/02_standardize_fallback.py"] + cfg_args),
            ("03. Baseline TTC & Coverage (Raw)", [py, "scripts/03_type_token_coverage.py", "--mode", "raw", "--output-prefix", "raw"] + cfg_args),
            ("04. Automated Noise Diagnosis", [py, "scripts/04_diagnose_noise.py"] + cfg_args),
            ("05. Iterative Cleaning & Clean TTC", [py, "scripts/05_clean_corpus.py"] + cfg_args),
            ("06. Rule-Based Sentence Segmentation", [py, "scripts/06_sentence_segmenter.py"] + cfg_args),
            ("07. Length Analysis & 300-DPI Plots", [py, "scripts/07_length_analysis_plots.py"] + cfg_args),
        ]
    )

    t_start = time.perf_counter()
    pbar = tqdm(total=len(steps) + 2, desc=f"Phase-1 ({mode_label})", unit="stage")

    run_unit_tests(cfg, logger)
    pbar.update(1)

    for label, cmd in steps:
        run_step(label, cmd, logger)
        pbar.update(1)

    run_step("08. Scientific Report Generation", [py, "scripts/08_generate_report.py"] + cfg_args, logger)
    pbar.update(1)
    pbar.close()

    total_time = time.perf_counter() - t_start
    logger.info(f"=== PIPELINE COMPLETE ({mode_label}) in {total_time:.1f}s ===")
    logger.info(f"Final corpus: {resolve_path(cfg['paths']['final_corpus'])}")
    logger.info(f"HTML Report:  {resolve_path(cfg['paths']['report_html'])}")
    logger.info(f"MD Report:    {resolve_path(cfg['paths']['report_md'])}")


if __name__ == "__main__":
    main()
