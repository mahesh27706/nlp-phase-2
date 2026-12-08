"""Step 2 Wrapper: Cross-platform Encoding & Line-Ending Standardization."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import ensure_dirs, load_config, resolve_path, save_json, setup_logger


def find_bash_executable() -> str | None:
    """Locate bash (native Unix, WSL, or Git for Windows bash)."""
    candidates = [
        shutil.which("bash"),
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            # Avoid Windows System32 bash stub if WSL isn't installed
            if "system32" in c.lower():
                continue
            return str(c)
    return None


def inspect_bytes_and_lines(path: Path) -> dict:
    """Inspect byte count, line count, BOM presence, and CRLF count using streaming."""
    byte_count = path.stat().st_size
    line_count = 0
    crlf_count = 0
    has_bom = False
    with path.open("rb") as f:
        head = f.read(3)
        has_bom = head == b"\xef\xbb\xbf"
        f.seek(0)
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            line_count += chunk.count(b"\n")
            crlf_count += chunk.count(b"\r\n")
    return {
        "bytes": byte_count,
        "lines": line_count,
        "crlf_lines": crlf_count,
        "has_utf8_bom": has_bom,
    }


def python_fallback_standardize(raw_path: Path, out_path: Path, log_path: Path, logger) -> str:
    """Pure-Python UTF-8 + LF standardization fallback if Unix tools are unavailable."""
    demo_src = raw_path.parent / "encoding_demo_utf16_crlf.txt"
    demo_src.write_bytes(b"\xff\xfe" + "తెలుగు టెస్ట్\r\nరెండవ వరుస\r\n".encode("utf-16le"))
    demo_decoded = demo_src.read_bytes().decode("utf-16").replace("\r\n", "\n")
    demo_out = raw_path.parent / "encoding_demo_utf8.txt"
    demo_out.write_text(demo_decoded, encoding="utf-8", newline="\n")

    raw_bytes = raw_path.read_bytes()
    encoding_used = "utf-8"
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding_used = "utf-16"
    elif raw_bytes.startswith(b"\xef\xbb\xbf"):
        encoding_used = "utf-8-sig"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("r", encoding=encoding_used, errors="replace") as fin, out_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as fout:
        for line in fin:
            fout.write(line.rstrip("\r\n") + "\n")

    log_text = (
        "========================================================================\n"
        "STEP 2: PYTHON FALLBACK ENCODING & LINE-ENDING STANDARDIZATION\n"
        "========================================================================\n"
        f"Demo UTF-16LE+CRLF converted -> UTF-8 LF ({len(demo_out.read_bytes())} bytes)\n"
        f"Input: {raw_path} (detected={encoding_used})\n"
        f"Output: {out_path} (UTF-8, LF-only, no BOM)\n"
    )
    log_path.write_text(log_text, encoding="utf-8")
    logger.info("Standardized corpus via Python fallback.")
    return log_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardize corpus to UTF-8 and Unix LF.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    raw_path = resolve_path(cfg["paths"]["raw_corpus"])
    out_path = resolve_path(cfg["paths"]["standardized_corpus"])
    log_path = resolve_path(cfg["paths"]["logs_dir"]) / "encoding_verification.log"
    logger = setup_logger("02_standardize_encoding")

    before_stats = inspect_bytes_and_lines(raw_path)

    bash_exe = find_bash_executable()
    used_unix_shell = False
    if bash_exe:
        sh_script = PROJECT_ROOT / "scripts" / "02_standardize_encoding.sh"
        env = os.environ.copy()
        git_usr_bin = r"C:\Program Files\Git\usr\bin"
        if Path(git_usr_bin).exists():
            env["PATH"] = f"{git_usr_bin}{os.pathsep}{env.get('PATH', '')}"

        # Ensure script itself uses LF endings before running in bash
        sh_text = sh_script.read_text(encoding="utf-8").replace("\r\n", "\n")
        sh_script.write_text(sh_text, encoding="utf-8", newline="\n")

        cmd = [
            bash_exe,
            sh_script.relative_to(PROJECT_ROOT).as_posix(),
            raw_path.relative_to(PROJECT_ROOT).as_posix(),
            out_path.relative_to(PROJECT_ROOT).as_posix(),
            log_path.relative_to(PROJECT_ROOT).as_posix(),
        ]
        logger.info(f"Running Unix standardization script via {bash_exe} ...")
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode == 0 and out_path.exists():
            used_unix_shell = True
            logger.info("Unix file/iconv/dos2unix standardization succeeded.")
        else:
            logger.warning(f"Bash script failed (code={proc.returncode}): {proc.stderr.strip()}")

    if not used_unix_shell:
        python_fallback_standardize(raw_path, out_path, log_path, logger)

    after_stats = inspect_bytes_and_lines(out_path)
    summary = {
        "used_unix_shell_tools": used_unix_shell,
        "raw_path": str(raw_path),
        "standardized_path": str(out_path),
        "log_path": str(log_path),
        "before": before_stats,
        "after": after_stats,
    }
    save_json(summary, resolve_path(cfg["paths"]["metrics_dir"]) / "encoding_summary.json")
    logger.info(
        f"Encoding verified: {after_stats['bytes']:,} bytes, {after_stats['lines']:,} lines, "
        f"CRLF={after_stats['crlf_lines']}, BOM={after_stats['has_utf8_bom']}"
    )


if __name__ == "__main__":
    main()
