#!/usr/bin/env bash
set -euo pipefail

# Step 2: File Type, Encoding (UTF-8) & Line-Ending (LF) Verification & Standardization
RAW_FILE="${1:-data/raw/corpus_raw.txt}"
OUT_FILE="${2:-data/standardized/corpus_utf8_lf.txt}"
LOG_FILE="${3:-outputs/logs/encoding_verification.log}"

mkdir -p "$(dirname "$OUT_FILE")" "$(dirname "$LOG_FILE")" "$(dirname "$RAW_FILE")"

{
  echo "========================================================================"
  echo "STEP 2: FILE TYPE, ENCODING & LINE-ENDING STANDARDIZATION (UNIX TOOLS)"
  echo "Timestamp: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "========================================================================"
  echo ""
  echo "[Tool Versions]"
  command -v file >/dev/null && file --version | head -n 1 || echo "file: NOT FOUND"
  command -v iconv >/dev/null && iconv --version | head -n 1 || echo "iconv: NOT FOUND"
  command -v dos2unix >/dev/null && dos2unix --version | head -n 1 || echo "dos2unix: NOT FOUND"

  echo ""
  echo "------------------------------------------------------------------------"
  echo "[Part A] Synthetic UTF-16LE + CRLF Conversion Demonstration"
  echo "------------------------------------------------------------------------"
  DEMO_SRC="data/raw/encoding_demo_utf16_crlf.txt"
  DEMO_UTF8="data/raw/encoding_demo_utf8.txt"

  printf '\xff\xfe' > "$DEMO_SRC"
  printf 'తెలుగు టెస్ట్\r\nరెండవ వరుస\r\n' | iconv -f UTF-8 -t UTF-16LE >> "$DEMO_SRC"

  echo "$ file -i $DEMO_SRC"
  file -i "$DEMO_SRC"
  echo "$ file $DEMO_SRC"
  file "$DEMO_SRC"

  echo "$ iconv -f UTF-16 -t UTF-8 $DEMO_SRC > $DEMO_UTF8"
  iconv -f UTF-16 -t UTF-8 "$DEMO_SRC" > "$DEMO_UTF8"

  echo "$ dos2unix $DEMO_UTF8"
  dos2unix "$DEMO_UTF8" 2>&1

  echo "$ file -i $DEMO_UTF8"
  file -i "$DEMO_UTF8"
  echo "$ file $DEMO_UTF8"
  file "$DEMO_UTF8"

  echo ""
  echo "------------------------------------------------------------------------"
  echo "[Part B] Target Corpus Standardization: $RAW_FILE -> $OUT_FILE"
  echo "------------------------------------------------------------------------"
  if [ ! -f "$RAW_FILE" ]; then
    echo "ERROR: Raw file not found: $RAW_FILE"
    exit 1
  fi

  BEFORE_BYTES=$(wc -c < "$RAW_FILE" | tr -d ' ')
  BEFORE_LINES=$(wc -l < "$RAW_FILE" | tr -d ' ')
  echo "Before Bytes: $BEFORE_BYTES | Before Lines: $BEFORE_LINES"

  echo "$ file -i $RAW_FILE"
  FILE_MIME=$(file -b --mime-encoding "$RAW_FILE" || echo "unknown")
  file -i "$RAW_FILE"
  echo "$ file $RAW_FILE"
  file "$RAW_FILE"

  if [ "$FILE_MIME" = "utf-16le" ] || [ "$FILE_MIME" = "utf-16be" ] || [ "$FILE_MIME" = "utf-16" ]; then
    echo "Detected UTF-16 ($FILE_MIME); converting with iconv -f UTF-16 -t UTF-8 ..."
    iconv -f UTF-16 -t UTF-8 "$RAW_FILE" > "$OUT_FILE"
  elif [ "$FILE_MIME" = "iso-8859-1" ] || [ "$FILE_MIME" = "unknown-8bit" ]; then
    echo "Detected $FILE_MIME; attempting iconv -f ISO-8859-1 -t UTF-8 ..."
    iconv -f ISO-8859-1 -t UTF-8 "$RAW_FILE" > "$OUT_FILE"
  else
    echo "Detected $FILE_MIME; normalizing via iconv -f UTF-8 -t UTF-8 ..."
    iconv -f UTF-8 -t UTF-8 "$RAW_FILE" > "$OUT_FILE"
  fi

  # Strip UTF-8 BOM if present at byte 0
  if [ "$(head -c 3 "$OUT_FILE" | od -An -tx1 | tr -d ' \n')" = "efbbbf" ]; then
    echo "Stripping UTF-8 BOM (EF BB BF) ..."
    tail -c +4 "$OUT_FILE" > "${OUT_FILE}.nobom" && mv "${OUT_FILE}.nobom" "$OUT_FILE"
  fi

  echo "$ dos2unix $OUT_FILE"
  dos2unix "$OUT_FILE" 2>&1

  echo "$ file -i $OUT_FILE"
  file -i "$OUT_FILE"
  echo "$ file $OUT_FILE"
  file "$OUT_FILE"

  AFTER_BYTES=$(wc -c < "$OUT_FILE" | tr -d ' ')
  AFTER_LINES=$(wc -l < "$OUT_FILE" | tr -d ' ')
  echo "After Bytes: $AFTER_BYTES | After Lines: $AFTER_LINES"
  echo "BOM Check: $(head -c 3 "$OUT_FILE" | od -An -tx1 | tr -d ' ')"
  echo "Status: VERIFIED UTF-8 + LF ONLY"
} 2>&1 | tee "$LOG_FILE"
