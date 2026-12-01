"""CIC-DDoS2019 biçiminde küçük sentetik zip paketleri (yalnız test ve duman testi için).

Gerçek CSV'lerin tuzaklarını taklit eder: baştaki boşluklu başlıklar, iki kez
geçen "Fwd Header Length", "Infinity" değerleri, kimlikler dışında birebir aynı
satırlar, günden güne farklı yazılan etiketler ve test gününün eğitim gününden
önceki bir tarihte kaydedilmiş olması. Sayılar gerçeği temsil etmez.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FLOW_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
    "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max",
    "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length",
    "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets",
    "Subflow Bwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean",
    "Idle Std", "Idle Max", "Idle Min",
]
HEADER = (["Unnamed: 0", "Flow ID", " Source IP", " Source Port", " Destination IP", " Destination Port",
           " Protocol", " Timestamp"] + [" " + c for c in FLOW_FEATURES]
          + ["SimillarHTTP", " Inbound", " Label"])
CONSTANT = {"Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "CWE Flag Count",
            "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
            "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate"}

# sınıf → (protokol, ileri paket boyu ort., akış süresi ort., ileri paket sayısı ort.)
PROFILES = {
    "BENIGN": (6, 300.0, 5e6, 12.0),
    "DrDoS_DNS": (17, 1400.0, 2e3, 2.0), "DrDoS_LDAP": (17, 1300.0, 3e3, 2.0),
    "Syn": (6, 0.0, 5e4, 3.0), "UDP-lag": (17, 400.0, 1e4, 4.0), "WebDDoS": (6, 50.0, 1e6, 6.0),
    "TFTP": (17, 500.0, 8e4, 10.0),
    "Portmap": (17, 229.0, 1e3, 2.0), "LDAP": (17, 1300.0, 3e3, 2.0), "UDPLag": (17, 400.0, 1e4, 4.0),
}

# gün → (tarih, {dosya: [(ham etiket, satır, başlangıç, bitiş), ...]})
DAYS = {
    "01-12": ("2018-12-01", {
        "DrDoS_DNS": [("DrDoS_DNS", 1800, "10:52", "11:05")],
        "DrDoS_LDAP": [("DrDoS_LDAP", 1500, "11:22", "11:32")],
        "Syn": [("Syn", 1500, "13:29", "13:34")],
        "UDPLag": [("UDP-lag", 1200, "13:11", "13:15"), ("WebDDoS", 60, "13:18", "13:29")],
        "TFTP": [("TFTP", 1800, "13:35", "17:15")],
    }),
    "03-11": ("2018-11-03", {
        "Portmap": [("Portmap", 900, "09:43", "09:51")],
        "LDAP": [("LDAP", 1200, "10:21", "10:30")],
        "Syn": [("Syn", 1200, "11:28", "17:35")],
        "UDPLag": [("UDPLag", 900, "11:14", "11:24")],
    }),
}
BENIGN_PER_FILE = 250
NONFINITE_SHARE = {"DrDoS_DNS": 0.05, "Syn": 0.004}  # biri %1'in üstünde, biri altında
DUPLICATE_SHARE = 0.3


def _block(rng, raw_label, n, start, end, date):
    proto, fwd_len, duration, fwd_pkts = PROFILES[raw_label]
    n_unique = max(1, int(round(n * (1 - DUPLICATE_SHARE))))
    feats = pd.DataFrame(0.0, index=range(n_unique), columns=pd.Index(FLOW_FEATURES).unique())
    noise = lambda scale: rng.lognormal(0, scale, n_unique)
    feats["Flow Duration"] = np.round(duration * noise(0.5))
    feats["Total Fwd Packets"] = np.maximum(1, np.round(fwd_pkts * noise(0.3)))
    feats["Fwd Packet Length Mean"] = np.round(fwd_len * noise(0.15), 1)
    feats["Fwd Packet Length Max"] = feats["Fwd Packet Length Mean"] * 1.1
    feats["Total Length of Fwd Packets"] = feats["Fwd Packet Length Mean"] * feats["Total Fwd Packets"]
    feats["Flow Packets/s"] = feats["Total Fwd Packets"] / np.maximum(feats["Flow Duration"], 1) * 1e6
    feats["Flow Bytes/s"] = feats["Total Length of Fwd Packets"] / np.maximum(feats["Flow Duration"], 1) * 1e6
    feats["Flow IAT Mean"] = feats["Flow Duration"] / feats["Total Fwd Packets"]
    feats["Fwd Header Length"] = feats["Total Fwd Packets"] * (20 if proto == 6 else 8)
    feats["SYN Flag Count"] = 1.0 if raw_label == "Syn" else 0.0
    feats["Init_Win_bytes_forward"] = -1.0 if proto == 17 else np.round(rng.choice([8192, 29200, 65535], n_unique))
    feats["Average Packet Size"] = feats["Fwd Packet Length Mean"] * 1.05
    assigned = {"Flow Duration", "Total Fwd Packets", "Fwd Packet Length Mean", "Fwd Packet Length Max",
                "Total Length of Fwd Packets", "Flow Packets/s", "Flow Bytes/s", "Flow IAT Mean",
                "Fwd Header Length", "SYN Flag Count", "Init_Win_bytes_forward", "Average Packet Size"}
    for col in feats.columns.difference(sorted(assigned | CONSTANT)):
        feats[col] = np.round(rng.random(n_unique) * 10, 2)  # ayırt edici olmayan gürültü
    share = NONFINITE_SHARE.get(raw_label, 0.0)
    if share:
        bad = rng.random(n_unique) < share
        feats.loc[bad, "Flow Bytes/s"] = np.inf
    feats = feats.iloc[rng.integers(0, n_unique, n - n_unique).tolist() + list(range(n_unique))]
    feats = feats.sample(frac=1.0, random_state=int(rng.integers(1e9))).reset_index(drop=True)

    t0, t1 = pd.Timestamp(f"{date} {start}"), pd.Timestamp(f"{date} {end}")
    ts = t0 + (t1 - t0) * np.sort(rng.random(n))
    attack = raw_label != "BENIGN"
    src = pd.Series(["172.16.0.5"] * n if attack else [f"192.168.50.{i}" for i in rng.integers(5, 10, n)])
    sport = pd.Series(rng.integers(1024, 65535, n)).astype(str)
    dport = pd.Series(rng.integers(1, 65535, n)).astype(str)
    left = pd.DataFrame({
        "flow": src + "-192.168.50.4-" + sport + "-" + dport + f"-{proto}",
        "src": src, "sport": sport, "dst": "192.168.50.4", "dport": dport, "proto": proto,
        "ts": pd.Series(ts).dt.strftime("%Y-%m-%d %H:%M:%S.%f"),
    })
    mid = feats[FLOW_FEATURES]                      # kopya sütun ("Fwd Header Length") iki kez
    mid.columns = [f"f{i}" for i in range(mid.shape[1])]
    right = pd.DataFrame({
        "similar": "0",
        "inbound": 1 if attack else rng.integers(0, 2, n),  # IP'den türeyen bayrak: kestirme tuzağı
        "label": raw_label,
    }, index=range(n))
    return pd.concat([left, mid.reset_index(drop=True), right], axis=1)


SYNTHETIC_MAX_BYTES = 20_000_000  # sentetik zip'ler ~2 MB; bundan büyüğü gerçek veridir


def make_day_zip(day: str, out_dir: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed + int(day.replace("-", "")))
    date, files = DAYS[day]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"CSV-{day}.zip"
    if target.exists() and target.stat().st_size > SYNTHETIC_MAX_BYTES:
        raise FileExistsError(
            f"{target} gerçek veri gibi görünüyor ({target.stat().st_size:,} bayt); sentetik veri üzerine "
            "yazılmaz. DDOSXAI_DATA ayarlıysa testler ve smoke için kaldır."
        )
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, blocks in files.items():
            blocks = blocks + [("BENIGN", BENIGN_PER_FILE, "09:00", "17:30")]
            table = pd.concat([_block(rng, *block, date=date) for block in blocks], ignore_index=True)
            table.insert(0, "idx", range(len(table)))
            buf = io.StringIO()
            buf.write(",".join(HEADER) + "\n")
            table.to_csv(buf, header=False, index=False)
            zf.writestr(f"{day}/{fname}.csv", buf.getvalue().replace(",inf,", ",Infinity,"))
    return target


def make_synthetic(out_dir: Path, seed: int = 0) -> list[Path]:
    return [make_day_zip(day, out_dir, seed) for day in DAYS]
