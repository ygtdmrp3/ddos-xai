#!/usr/bin/env bash
# Docker test ortamında çalıştırır (Docker Desktop kurulu olmalı; kapalıysa açılır).
#
#   bash scripts/docker_run.sh <hedef>
#
#   check | test | smoke | data | baseline | g27 | g28 | g29 | all | e01_baseline … e12_rules
#   (hedeflerin anlamı: scripts/docker_entry.sh)
#
# İlk çalıştırmada imaj kurulur (birkaç dakika); sonra yalnız değişen kod kopyalanır.
# İş arka planda sürer: Terminal kapansa da devam eder, macOS'ta bilgisayar uyumaz.
# İlerleme: results/logs/<zaman>_docker_<hedef>.log    Son durum ve yüzde: results/logs/STATUS
# İş bitince (ya da hata verirse) macOS'ta sesli bildirim çıkar.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/results/logs"
mkdir -p "$LOGS"

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

# ------------------------------------------------------------------ başlatıcı
if [[ "${1:-}" != "--inner" ]]; then
  TARGET="${1:-}"
  case "$TARGET" in
    check|test|smoke|data|baseline|g27|g28|g29|all) ;;
    e0*) [[ -f "$ROOT/experiments/part2/$TARGET.yaml" ]] || { echo "Deney yok: $TARGET"; exit 2; } ;;
    *) usage ;;
  esac
  if [[ -f "$LOGS/.pid" ]] && kill -0 "$(cat "$LOGS/.pid")" 2>/dev/null; then
    echo "Zaten bir iş çalışıyor (PID $(cat "$LOGS/.pid")): $(cat "$LOGS/STATUS" 2>/dev/null || true)"
    exit 1
  fi
  LOG="$LOGS/$(date +%Y%m%d-%H%M%S)_docker_$TARGET.log"
  KEEP_AWAKE=""
  if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE="caffeinate -i"; fi
  # shellcheck disable=SC2086
  nohup $KEEP_AWAKE bash "$ROOT/scripts/docker_run.sh" --inner "$TARGET" "$LOG" > "$LOG" 2>&1 < /dev/null &
  echo $! > "$LOGS/.pid"
  echo "Başladı (Docker): $TARGET (PID $!)"
  echo "Kayıt:   $LOG"
  echo "İzlemek için: tail -f \"$LOG\""
  echo "Terminal'i kapatabilirsin; iş arka planda sürer."
  exit 0
fi

# ------------------------------------------------------------------ asıl iş
TARGET="$2"
LOG_NAME="$(basename "$3")"
COMPOSE=(docker compose -f "$ROOT/compose.yaml")

status() {
  echo "$(date '+%Y-%m-%d %H:%M:%S') $*" > "$LOGS/STATUS"
  echo "== $(date '+%H:%M:%S') $*"
}
notify() {
  if command -v osascript >/dev/null 2>&1; then
    osascript -e "display notification \"$1\" with title \"ddos-xai\" sound name \"Glass\"" >/dev/null 2>&1 || true
  fi
}
on_exit() {
  code=$?
  if [[ $code -ne 0 ]]; then
    status "HATA (Docker): $TARGET (çıkış $code), ayrıntı $LOG_NAME"
    notify "$TARGET (Docker) hata verdi; ayrıntı results/logs/$LOG_NAME"
  fi
  rm -f "$LOGS/.pid"
}
trap on_exit EXIT

if ! command -v docker >/dev/null 2>&1; then
  echo "docker komutu bulunamadı. Docker Desktop'ı kur: https://www.docker.com/products/docker-desktop/"
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  status "HAZIRLANIYOR (Docker): Docker Desktop açılıyor"
  if command -v open >/dev/null 2>&1; then open -a Docker || true; fi
  for _ in $(seq 1 90); do
    docker info >/dev/null 2>&1 && break
    sleep 2
  done
  docker info >/dev/null 2>&1 || { echo "Docker 3 dakikada açılmadı; Docker Desktop'ı elle açıp tekrar dene."; exit 1; }
fi
if [[ ! -d "$ROOT/../ddos-data" ]]; then
  echo "Uyarı: $ROOT/../ddos-data yok; veri gerektiren hedefler çalışmaz."
fi

# Konteyner Apple işlemcinin adını göremez; rapordaki donanım notu için içeri iletilir.
DDOSXAI_HOST_CPU="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
export DDOSXAI_HOST_CPU

status "HAZIRLANIYOR (Docker): imaj kuruluyor ($LOG_NAME)"
"${COMPOSE[@]}" build analiz
"${COMPOSE[@]}" run --rm -T analiz "$TARGET"
notify "$TARGET (Docker) bitti"
