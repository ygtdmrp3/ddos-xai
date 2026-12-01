# syntax=docker/dockerfile:1
# Analiz ortamı: testler, deneyler ve kıyaslar bu imajda çalışır.
# Sürümler sabittir: Python 3.13.18 (Mac'teki ortamla aynı) ve requirements.txt.
# Kurulum ve kullanım: README.md → "Docker test ortamı"; kısa yol: bash scripts/docker_run.sh test
FROM python:3.13.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    DDOSXAI_DATA=/data \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

# LightGBM'in Linux paketleri OpenMP çalışma kitaplığını (libgomp.so.1) sistemden ister.
# Debian deposu HTTPS ile denenir (bazı ağlar düz HTTP'yi engelliyor: 403). apt yine de
# kullanılamazsa pip kurulumundan sonra paketlerin kendi içindeki libgomp kopyası bağlanır.
RUN (sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
     && apt-get update \
     && apt-get install -y --no-install-recommends libgomp1 \
     && rm -rf /var/lib/apt/lists/*) \
 || echo "apt kullanılamadı; libgomp pip paketlerinden bağlanacak"

WORKDIR /app
# Önce yalnız bağımlılıklar: kod değişince bu katman yeniden kurulmaz.
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements.txt -r requirements-dev.txt

RUN python - <<'PY'
import ctypes, glob, os, subprocess, sys
try:
    ctypes.CDLL("libgomp.so.1")
    print("libgomp.so.1 sistemde var")
    sys.exit(0)
except OSError:
    pass
found = sorted(glob.glob("/usr/local/lib/python3*/site-packages/*.libs/libgomp*.so*"))
if not found:
    sys.exit("libgomp bulunamadı: ne apt ne de pip paketleri sağlayabildi")
os.symlink(found[0], "/usr/local/lib/libgomp.so.1")
subprocess.run(["ldconfig"], check=True)
ctypes.CDLL("libgomp.so.1")
print("libgomp.so.1 ->", found[0])
PY
RUN python -c "import lightgbm, xgboost, sklearn, shap; print('kütüphaneler yüklendi')"

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY tests ./tests
COPY experiments ./experiments
COPY scripts/docker_entry.sh ./scripts/docker_entry.sh

# Mac'ten gelen dosyaların izinleri yalnız sahibine açık olabiliyor (600); imajdaki kopyalar
# herkesçe okunabilir yapılır. Konteyner root olarak çalışır: Docker Desktop'ta bağlanan
# veri ve sonuç klasörlerine yazabilmek için en güvenilir yol budur. Ağa hizmet açmaz.
RUN chmod -R a+rX /app && mkdir -p /app/results /data

ENTRYPOINT ["bash", "/app/scripts/docker_entry.sh"]
CMD ["check"]
