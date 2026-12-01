# ddos-xai: açıklanabilir ve hafif DDoS tespiti ve engelleme

YZL-405 Part 2 projesinin kodu. CIC-DDoS2019'un resmi gün bölmesinde, sızıntıya
karşı denetlenmiş bir veri hattıyla az öznitelikli modeller eğitilir; kararlar SHAP
ile açıklanır ve engelleme kural metnine dönüştürülür. Kararlar `configs/base.yaml`
içinde ayar değeri olarak tutulur (bkz. *Kararlar nerede?*).

## Hızlı başlangıç

Python 3.11–3.13 gerekir. macOS'taki `/usr/bin/python3` 3.9 olduğu için yetmez
(`brew install python@3.12`).

```bash
git clone https://github.com/ygtdmrp3/ddos-xai.git && cd ddos-xai
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
PYTHONPATH=src .venv/bin/pytest                    # birim, sızıntı ve uçtan uca testler (sentetik veri)
PYTHONPATH=src .venv/bin/python -m ddosxai smoke   # tüm hat sentetik veride, gerçek veri gerekmez
```

## Gerçek veri: CIC-DDoS2019

1. [UNB sayfasındaki](https://www.unb.ca/cic/datasets/ddos-2019.html) indirme
   butonundan **CSV-01-12.zip** ve **CSV-03-11.zip** dosyalarını indir. Zip'leri açma;
   kod onları doğrudan okur.
2. İki zip'i deponun yanındaki `ddos-data/raw/` klasörüne koy (`yzl405/ddos-data/raw/`).
   Kod veriyi varsayılan olarak orada arar. Başka bir yerde tutacaksan
   `export DDOSXAI_DATA=<klasör>` ile göster.
3. Aşağıdaki dört adım sırayla çalıştırılır; her komutun başına
   `PYTHONPATH=src .venv/bin/python -m ddosxai` gelir:

| Komut | İş takibi | Ne yapar | Çıktı |
|---|---|---|---|
| `ingest` | G2.3 | zip → gün/dosya başına Parquet | `../ddos-data/interim/<gün>/` |
| `verify-days` | G2.4, K1 | gün sırasını zaman damgasından çıkarır | `results/data_checks/day_order.json` |
| `prepare` | G2.5, K2–K5 | tekrar silme, NaN/Inf, örnekleme, bölme | `results/data_checks/cleaning_*.csv` |
| `run experiments/part2/e01_baseline.yaml` | G2.6 | tüm özniteliklerle LR + RF | `results/e01_baseline_lr_rf/` |

Bir milyon satırda ingest 6 sn, prepare 2 sn sürdü (2 çekirdekli makine). Tam veri
(~70 milyon akış) için 10 dakika civarı ve 20 GB kadar boş disk hesapla.

`ingest` ve `prepare` yarıda kesilebilir: biten parçalar ve taranan dosyalar
kaydedilir, aynı komut tekrar çalıştırılınca kaldığı yerden devam eder. Süre
sınırlı bir ortamda `--max-seconds 100` verilirse adım o süreden sonra ilk uygun
yerde durur (çıkış kodu 3); bitene kadar aynı komut tekrarlanır. `--workers 4`
farklı CSV dosyalarını ayrı süreçlerde işler; sonucu değiştirmez.

```bash
PYTHONPATH=src python -m ddosxai ingest  --max-seconds 100 --workers 4   # 3 dönerse tekrarla
PYTHONPATH=src python -m ddosxai prepare --max-seconds 100 --workers 4
```

## Kendi bilgisayarında uzun çalıştırma

`scripts/mac_run.sh` işi arka planda ve süre sınırı olmadan çalıştırır: Terminal
penceresi kapansa da sürer, macOS'ta iş boyunca bilgisayar uykuya geçmez. İlk
seferde ortamı sabit sürümlerle `~/.venvs/ddos-xai` altına kurar (Python 3.11–3.13
gerekir; xgboost ve lightgbm için macOS'ta `brew install libomp`).

```bash
bash scripts/mac_run.sh baseline        # testler + e01 + e02 (hedefler: check, test, baseline, data)
tail -f results/logs/*_baseline.log     # ilerleme; son durum results/logs/STATUS
```

## Docker test ortamı

Testler, deneyler ve kıyaslar tek bir imajda, sabit sürümlerle çalışır (Python 3.13.18 ve
`requirements.txt`). Ham veri ve sonuçlar imaja girmez: `../ddos-data` → `/data`,
`results/` → `/app/results` olarak bağlanır. Docker Desktop kurulu olmalıdır.

```bash
bash scripts/docker_run.sh all          # testler + e01–e12 baştan, arka planda; Terminal kapanabilir
cat results/logs/STATUS                 # adım ve yüzde
docker compose run --rm analiz test     # ya da doğrudan (ön planda)
```

Hedefler: `check`, `test` (JUnit raporu `results/tests/`), `smoke`, `data`, `baseline`, `g27`,
`g28` (literatür yeniden üretimi ve çalışma noktası), `g29` (SHAP gerekçeli kural metni; çalıştırılmaz), `all` ya da tek deney (`e04_models_selected` gibi). İlk çalıştırmada imaj kurulur.
`all` deneyleri her seferinde baştan hesaplar: önceki `results/e0*` klasörleri silinmez,
`results/_onceki/<zaman>/` altına taşınır. Öteki hedefler kaldığı yerden devam eder.

## Kararlar nerede?

Bütün kararlar `configs/base.yaml` içinde ayar değeri olarak durur. Bir karar
değişirse kod değil bu dosya değişir. Deney dosyaları (`experiments/part2/*.yaml`)
`base:` satırıyla bu dosyayı devralır. Her deney `results/<ad>/` altına
`metrics.csv`, `per_type.csv`, `config_resolved.yaml` ve `run_info.json` yazar.
Rapordaki her sayı bu dosyalardan gelir.

| Karar | Ayar |
|---|---|
| K1: resmi gün bölmesi; test günü önce kaydedildiği için adı "gün (oturum) bazlı" | `days` |
| K2: doğrulama, her sınıfın zamana göre sıralı akışlarının son %20'si | `validation` |
| K3 + K13: IP, port, zaman damgası ve Inbound modele girmez | `columns.exclude_from_model` |
| K4: tekrarlar silinir; NaN/Inf atılır, sınıf kaybı %1'i aşarsa medyanla doldurulur | `cleaning` |
| K5: normal trafiğin tamamı, saldırı türü başına en fazla 20.000 akış | `sampling` |
| K6: ölçekleme ve doldurma yalnız eğitimde fit edilir | `preprocessing` |
| K7: ana ölçüt test gününde ikili makro F1; PortMap ayrıca | `evaluation` |

## Klasörler

```
src/ddosxai/        kod
  data/             şema, ingest, gün sırası, örnekleme ve bölme
  features/         model girdisi; korelasyon → MI → SHAP ile öznitelik seçimi
  models/           LR, Karar Ağacı, RF, XGBoost, LightGBM, MLP
  eval/             ölçütler ve karar süresi
  explain/          SHAP yardımcıları
  literature.py     G2.8: Golchin vd., Aslan ve Kayacan çalışmalarının yeniden üretimi, çalışma noktası
  rules.py          G2.9: SHAP gerekçeli kural metni (çalıştırılmaz)
experiments/part2/  ders deneyleri (yaml)
docker/             Docker test ortamı (Dockerfile)
tests/              unit/ (şema, örnekleme, sızıntı), integration/ (uçtan uca)
reports/part2_ieee/ rapor notları
results/            Docker'da üretilen e01–e12 çıktıları (kayıtlar ve eski çalıştırmalar hariç)
```

## macOS notları

- `xgboost` veya `lightgbm` içe aktarılırken libomp hatası çıkarsa
  `brew install libomp` komutunu çalıştır. LR ve RF deneyleri bu iki pakete bağlı değil.
- Karar süresi iki biçimde ölçülür: toplu tahminde akış başına süre ve tek tek
  tahmin (`n_jobs=1`, sklearn hattının yükü dahil). 1 ms hedefi raporda ikisiyle
  birlikte tartışılır.

## Sürüm

Rapordaki sonuçlar `v0.2-part2` etiketindeki koda aittir.
