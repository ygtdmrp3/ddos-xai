#!/usr/bin/env bash
# Docker imajının giriş noktası: hedefi adım adım çalıştırır.
#
#   docker compose run --rm analiz <hedef>
#
#   check     ortam bilgisi (sürümler, işlemci)
#   test      testler (JUnit raporu: results/tests/)
#   smoke     sentetik veriyle uçtan uca duman testi
#   data      ingest → verify-days → prepare (ham zip'ten örnekleme kadar)
#   baseline  testler + e01 + e02
#   g27       testler + e03 seçim + e04 modeller + e05 çok sınıflı + e06 LOAO + e07 SHAP
#   g28       testler + e08–e10 literatür yeniden üretimi ([9], [10], [6]) + e11 çalışma noktası
#   g29       testler + e12 kural metni prototipi (SHAP gerekçeli, çalıştırılmaz)
#   all       testler + e01–e12 baştan (eski sonuçlar silinmez, results/_onceki/<zaman>/ altına taşınır)
#   e0…       tek bir deney (ör. e04_models_selected)
#
# İlerleme ve son durum results/logs/STATUS dosyasına yazılır (Mac'teki betikle aynı dosya).
set -euo pipefail

APP="${APP_DIR:-/app}"
PY="${PYTHON:-python}"
cd "$APP"
LOGS="$APP/results/logs"
mkdir -p "$LOGS" "$APP/results/tests"
TARGET="${1:-check}"

usage() {
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}
status() {
  echo "$(date '+%Y-%m-%d %H:%M:%S') $*" > "$LOGS/STATUS"
  echo "== $(date '+%H:%M:%S') $*"
}
STEP=0
TOTAL=1
step() {
  STEP=$((STEP + 1))
  status "ÇALIŞIYOR (Docker): $TARGET [$STEP/$TOTAL, %$((100 * (STEP - 1) / TOTAL))] $*"
}
on_exit() {
  code=$?
  if [[ $code -ne 0 && $code -ne 2 ]]; then status "HATA (Docker): $TARGET (çıkış $code)"; fi
}
trap on_exit EXIT
run() {
  echo "\$ python $*"
  "$PY" "$@"
}
env_report() {
  step "ortam"
  "$PY" - <<'EOF'
import os, platform, time
from importlib import metadata
from ddosxai.experiment import _cpu_model
print("Platform:", platform.platform(), "| Python", platform.python_version())
print("İşlemci:", _cpu_model(), "| çekirdek:", os.cpu_count(), "| saat:", time.strftime("%H:%M %Z"))
for pkg in ("numpy", "pandas", "pyarrow", "scikit-learn", "xgboost", "lightgbm", "shap"):
    print(f"  {pkg}: {metadata.version(pkg)}")
import lightgbm, xgboost  # noqa: F401,E401  - OpenMP eksikse burada düşer
print("Veri klasörü:", os.environ.get("DDOSXAI_DATA"), "| var mı:", os.path.isdir(os.environ.get("DDOSXAI_DATA", "")))
EOF
}
tests() {
  step "testler"
  run -m pytest -p no:cacheprovider tests --junitxml="results/tests/junit_$(date +%Y%m%d-%H%M%S).xml"
}
experiment() {  # experiment <ad> <açıklama>
  step "$2"
  run -m ddosxai run "experiments/part2/$1.yaml"
}
baseline() {
  experiment e01_baseline "e01 taban deney"
  for k in timestamp ip port all; do
    experiment "e02_ids_$k" "e02 kimlik sütunu sınaması ($k)"
  done
}
g27() {
  experiment e03_feature_selection "e03 öznitelik seçimi"
  experiment e04_models_selected "e04 altı model ve ayar"
  experiment e05_multiclass "e05 çok sınıflı ölçüt"
  experiment e06_loao "e06 LOAO"
  experiment e07_shap "e07 SHAP"
}
g28() {
  experiment e08_lit_aslan "e08 [9] Aslan yeniden üretimi"
  experiment e09_lit_kayacan "e09 [10] Kayacan yeniden üretimi"
  experiment e10_lit_golchin "e10 [6] Golchin yeniden üretimi"
  experiment e11_operating_point "e11 çalışma noktası"
}
g29() {
  experiment e12_rules "e12 kural metni prototipi"
}

case "$TARGET" in
  check)    TOTAL=1; env_report ;;
  test)     TOTAL=2; env_report; tests ;;
  smoke)    TOTAL=2; env_report; step "duman testi"; run -m ddosxai smoke ;;
  data)
    TOTAL=4; env_report
    WORKERS="$(nproc 2>/dev/null || echo 2)"
    step "ingest"; run -m ddosxai ingest --workers "$WORKERS"
    step "gün sırası"; run -m ddosxai verify-days
    step "prepare"; run -m ddosxai prepare --workers "$WORKERS"
    ;;
  baseline) TOTAL=7; env_report; tests; baseline ;;
  g27)      TOTAL=7; env_report; tests; g27 ;;
  g28)      TOTAL=6; env_report; tests; g28 ;;
  g29)      TOTAL=3; env_report; tests; g29 ;;
  all)      TOTAL=17; env_report; tests; run -m ddosxai archive; baseline; g27; g28; g29 ;;
  e0*)
    [[ -f "experiments/part2/$TARGET.yaml" ]] || { echo "Deney yok: $TARGET"; exit 2; }
    TOTAL=2; env_report; experiment "$TARGET" "$TARGET"
    ;;
  -h|--help|help) usage ;;
  *) echo "Bilinmeyen hedef: $TARGET"; usage ;;
esac
status "BİTTİ (Docker): $TARGET [$TOTAL/$TOTAL, %100]"
