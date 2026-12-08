"""Shared configuration, Unicode helpers, logging, and font setup utilities."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the central config.yaml file."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Ensure all required data, output, and report directories exist."""
    dirs = [
        resolve_path("data/raw"),
        resolve_path("data/standardized"),
        resolve_path("data/cleaned"),
        resolve_path("data/final"),
        resolve_path(cfg["paths"]["metrics_dir"]),
        resolve_path(cfg["paths"]["logs_dir"]),
        resolve_path(cfg["paths"]["plots_dir"]),
        resolve_path(cfg["paths"]["fonts_dir"]),
        resolve_path(cfg["paths"]["report_md"]).parent,
        resolve_path("notebooks"),
    ]
    if "phase2" in cfg:
        p2 = cfg["phase2"]["paths"]
        dirs.extend([
            resolve_path(p2["splits_dir"]),
            resolve_path(p2["ner_data_dir"]),
            resolve_path(p2["models_dir"]),
            resolve_path(p2["metrics_dir"]),
            resolve_path(p2["plots_dir"]),
            resolve_path(p2["logs_dir"]),
        ])
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Create a UTF-8 safe console + optional file logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def save_json(data: Any, path: Path) -> None:
    """Write JSON with readable indentation and preserved Indic Unicode characters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_script_bounds(cfg: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return integer code-point bounds for the target script block and native digits."""
    lang = cfg["language"]
    block_start = int(lang["unicode_block_start"], 16)
    block_end = int(lang["unicode_block_end"], 16)
    digit_start = int(lang["native_digits_start"], 16)
    digit_end = int(lang["native_digits_end"], 16)
    return block_start, block_end, digit_start, digit_end


def build_script_char_class(cfg: dict[str, Any], include_digits: bool = False) -> str:
    """Return a regex character range string for the configured Indic script."""
    b_start, b_end, d_start, d_end = get_script_bounds(cfg)
    if include_digits:
        return f"\\u{b_start:04X}-\\u{b_end:04X}"
    # Exclude native script digits if splitting lexical words from numerals
    ranges: list[str] = []
    if d_start > b_start:
        ranges.append(f"\\u{b_start:04X}-\\u{d_start - 1:04X}")
    if d_end < b_end:
        ranges.append(f"\\u{d_end + 1:04X}-\\u{b_end:04X}")
    return "".join(ranges)


def is_target_indic_letter(ch: str, cfg: dict[str, Any]) -> bool:
    """Check if a character is a letter/mark in the configured Indic block (excluding native digits)."""
    cp = ord(ch)
    b_start, b_end, d_start, d_end = get_script_bounds(cfg)
    return b_start <= cp <= b_end and not (d_start <= cp <= d_end)


def is_native_digit(ch: str, cfg: dict[str, Any]) -> bool:
    """Check if a character is a native script digit."""
    cp = ord(ch)
    _, _, d_start, d_end = get_script_bounds(cfg)
    return d_start <= cp <= d_end


def is_indic_letter_or_mark(ch: str, cfg: dict[str, Any]) -> bool:
    """Alias used for alphabetic script-ratio calculations."""
    return is_target_indic_letter(ch, cfg)


def ensure_indic_font(cfg: dict[str, Any], logger: logging.Logger | None = None) -> Path | None:
    """Locate or download the configured Google Noto Sans font for matplotlib plotting."""
    fonts_cfg = cfg["fonts"]
    font_name = fonts_cfg["noto_font_filename"]
    fonts_dir = resolve_path(cfg["paths"]["fonts_dir"])
    fonts_dir.mkdir(parents=True, exist_ok=True)
    local_font = fonts_dir / font_name

    # Check bundled fonts dir first, then common OS font directories
    search_candidates = [
        local_font,
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font_name,
        Path("/usr/share/fonts/truetype/noto") / font_name,
        Path("/usr/share/fonts/noto") / font_name,
        Path.home() / ".local/share/fonts" / font_name,
    ]
    for candidate in search_candidates:
        if candidate.exists() and candidate.stat().st_size > 10_000:
            if logger:
                logger.info(f"Using Indic font: {candidate}")
            return candidate

    # Download Noto Sans font automatically
    for url in fonts_cfg.get("download_urls", []):
        try:
            if logger:
                logger.info(f"Downloading Indic font from {url} ...")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            if len(resp.content) > 10_000:
                local_font.write_bytes(resp.content)
                if logger:
                    logger.info(f"Saved Indic font to {local_font} ({len(resp.content):,} bytes)")
                return local_font
        except Exception as exc:
            if logger:
                logger.warning(f"Font download failed from {url}: {exc}")

    if logger:
        logger.warning("Could not locate or download Noto Sans Indic font; falling back to system fonts.")
    return None


def strip_invisible_controls(text: str) -> str:
    """Remove zero-width space, BOM, soft hyphen, and C0/C1 control chars while keeping ZWJ/ZWNJ."""
    return re.sub(r"[\u200B\uFEFF\u00AD\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F]", "", text)
