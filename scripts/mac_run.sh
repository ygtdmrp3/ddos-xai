#!/usr/bin/env bash
# Uzun işleri kendi bilgisayarında, süre sınırı olmadan çalıştırır (macOS ya da Linux).
#
#   bash scripts/mac_run.sh <hedef>
#
#   check     yalnız ortamı kur ve denetle (Python 3.11–3.13, sabit sürümler, libomp)
#   test      testler
#   baseline  testler + e01 taban deney + e02 kimlik sütunu sınamaları
#   data      ingest → verify-days → prepare (ham zip'ten örnekleme kadar)
#   g27       testler + e03 seçim + e04 modeller + e05 çok sınıflı + e06 LOAO + e07 SHAP
#
# İş arka planda sürer: Terminal penceresi kapansa da devam eder. macOS'ta iş
# boyunca bilgisayar uykuya geçmez (caffeinate); dizüstünde kapağı açık ve şarjda tut.
# İlerleme: results/logs/<zaman>_<hedef>.log    Son durum ve yüzde: results/logs/STATUS
# İş bitince (ya da hata verirse) macOS'ta sesli bildirim çıkar.
# Ortam deponun dışında kurulur (varsayılan ~/.venvs/ddos-xai; DDOSXAI_VENV ile değişir),
# böylece masaüstü iCloud ile eşitleniyorsa binlerce paket dosyası eşitlenmez.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/results/logs"
VENV="${DDOSXAI_VENV:-$HOME/.venvs/ddos-xai}"
TARGETS="check test baseline data g27"
mkdir -p "$LOGS"

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

# ------------------------------------------------------------------ başlatıcı
if [[ "${1:-}" != "--inner" ]]; then
  TARGET="${1:-}"
  [[ -n "$TARGET" && " $TARGETS " == *" $TARGET "* ]] || usage
  if [[ -f "$LOGS/.pid" ]] && kill -0 "$(cat "$LOGS/.pid")" 2>/dev/null; then
    echo "Zaten bir iş çalışıyor (PID $(cat "$LOGS/.pid")): $(cat "$LOGS/STATUS" 2>/dev/null || true)"
    exit 1
  fi
  LOG="$LOGS/$(date +%Y%m%d-%H%M%S)_$TARGET.log"
  KEEP_AWAKE=""
  if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; fi
  # shellcheck disable=SC2086
  nohup $KEEP_AWAKE bash "$ROOT/scripts/mac_run.sh" --inner "$TARGET" "$LOG" > "$LOG" 2>&1 < /dev/null &
  echo $! > "$LOGS/.pid"
  echo "Başladı: $TARGET (PID $!)"
  echo "Kayıt:   $LOG"
  echo "İzlemek için: tail -f \"$LOG\""
  echo "Terminal'i kapatabilirsin; iş arka planda sürer."
  exit 0
fi

# ------------------------------------------------------------------ asıl iş
TARGET="$2"
LOG_NAME="$(basename "$3")"
cd "$ROOT"

status() {
  echo "$(date '+%Y-%m-%d %H:%M:%S') $*" > "$LOGS/STATUS"
  echo "== $(date '+%H:%M:%S') $*"
}
notify() {
  if command -v osascript >/dev/null 2>&1; then
    osascript -e "display notification \"$1\" with title \"ddos-xai\" sound name \"Glass\"" >/dev/null 2>&1 || true
  fi
}
STEP=0
TOTAL=1
step() {  # adım sayacı: STATUS'ta [adım/toplam, yüzde] görünür
  STEP=$((STEP + 1))
  status "ÇALIŞIYOR: $TARGET [$STEP/$TOTAL, %$((100 * (STEP - 1) / TOTAL))] $*"
}
on_exit() {
  code=$?
  if [[ $code -ne 0 ]]; then
    status "HATA: $TARGET (çıkış $code), ayrıntı $LOG_NAME"
    notify "$TARGET hata verdi; ayrıntı results/logs/$LOG_NAME"
  fi
  rm -f "$LOGS/.pid"
}
trap on_exit EXIT
case "$TARGET" in
  check) TOTAL=1 ;;
  test) TOTAL=2 ;;
  baseline) TOTAL=7 ;;
  data) TOTAL=4 ;;
  g27) TOTAL=7 ;;
esac
step "ortam ($LOG_NAME)"

find_python() {
  local c
  for c in python3.13 python3.12 python3.11 \
           /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
           /usr/local/bin/python3.13 /usr/local/bin/python3.12 /usr/local/bin/python3.11 \
           /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 \
           /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 \
           python3; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
      command -v "$c"
      return 0
    fi
  done
  return 1
}

if ! PY="$(find_python)"; then
  echo "Python 3.11–3.13 bulunamadı (sabit sürümler bunu istiyor)."
  echo "Kurmak için birini seç:"
  echo "  - https://www.python.org/downloads/ adresinden Python 3.12 yükleyicisi"
  echo "  - Homebrew varsa: brew install python@3.12"
  echo "Sonra aynı komutu tekrar çalıştır."
  exit 1
fi
echo "Python: $PY ($("$PY" --version 2>&1))"

hash_cmd() { if command -v shasum >/dev/null 2>&1; then shasum -a 256; else sha256sum; fi; }
REQ_HASH="$(cat requirements.txt requirements-dev.txt | hash_cmd | cut -c1-16)"
if [[ ! -x "$VENV/bin/python" || "$(cat "$VENV/.req_hash" 2>/dev/null || true)" != "$REQ_HASH" ]]; then
  echo "Ortam kuruluyor: $VENV (ilk seferde birkaç dakika sürebilir)"
  mkdir -p "$(dirname "$VENV")"
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
  "$VENV/bin/python" -m pip install --quiet -r requirements.txt -r requirements-dev.txt
  echo "$REQ_HASH" > "$VENV/.req_hash"
fi

run() {
  echo "\$ $*"
  PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" "$@"
}

# Ortam raporu; xgboost/lightgbm macOS'ta libomp ister.
HAS_BOOST=1
run - <<'EOF' || HAS_BOOST=0
import os, platform, sys
from importlib import metadata
print("Platform:", platform.platform(), "| çekirdek:", os.cpu_count())
for pkg in ("numpy", "pandas", "pyarrow", "scikit-learn", "xgboost", "lightgbm", "shap"):
    print(f"  {pkg}: {metadata.version(pkg)}")
try:
    import lightgbm, xgboost  # noqa: F401
except Exception as exc:  # libomp eksikse burada düşer
    print("UYARI: xgboost/lightgbm yüklenemedi:", str(exc).splitlines()[0])
    print("       macOS'ta çözüm: brew install libomp  (LR, RF, DT, MLP bunsuz da çalışır)")
    sys.exit(3)
EOF
PYTEST_K=()
if [[ $HAS_BOOST -eq 0 ]]; then PYTEST_K=(-k "not xgb and not lgbm"); fi
WORKERS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)"

tests() {
  step "testler"
  run -m pytest -p no:cacheprovider tests "${PYTEST_K[@]+"${PYTEST_K[@]}"}"
}
experiment() {  # experiment <ad> <açıklama>
  step "$2"
  run -m ddosxai run "experiments/part2/$1.yaml"
}

case "$TARGET" in
  check)
    ;;
  test)
    tests
    ;;
  baseline)
    tests
    experiment e01_baseline "e01 taban deney"
    for k in timestamp ip port all; do
      experiment "e02_ids_$k" "e02 kimlik sütunu sınaması ($k)"
    done
    ;;
  data)
    step "ingest"; run -m ddosxai ingest --workers "$WORKERS"
    step "gün sırası"; run -m ddosxai verify-days
    step "prepare"; run -m ddosxai prepare --workers "$WORKERS"
    ;;
  g27)
    if [[ $HAS_BOOST -eq 0 ]]; then
      echo "g27 xgboost ve lightgbm ister; önce: brew install libomp"
      exit 1
    fi
    tests
    experiment e03_feature_selection "e03 öznitelik seçimi"
    experiment e04_models_selected "e04 altı model ve ayar"
    experiment e05_multiclass "e05 çok sınıflı ölçüt"
    experiment e06_loao "e06 LOAO"
    experiment e07_shap "e07 SHAP"
    ;;
esac
status "BİTTİ: $TARGET [$TOTAL/$TOTAL, %100] ($LOG_NAME)"
notify "$TARGET bitti"
