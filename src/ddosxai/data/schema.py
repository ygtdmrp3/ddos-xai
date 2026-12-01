"""CIC-DDoS2019 sütun ve etiket şeması.

Ham CSV başlıklarında baştaki boşluklar (" Source IP") ve iki kez geçen
"Fwd Header Length" vardır; etiketler de günden güne farklı yazılır
("DrDoS_DNS", "UDP-lag", "UDPLag", "Portmap"). Hepsi burada tek ada indirgenir.
"""
from __future__ import annotations

import re

import pandas as pd

LABEL = "Label"
LABEL_RAW = "label_raw"
SOURCE_FILE = "source_file"
DAY = "day"
TIMESTAMP = "Timestamp"
BENIGN = "Benign"

# Ingest sırasında hiç yazılmayan sütunlar (K3): satır numarası, akış kimliği
# (IP ve portlardan türetilir) ve neredeyse hep boş olan SimillarHTTP.
DISCARD_COLUMNS = ["Unnamed: 0", "Flow ID", "SimillarHTTP"]

# Parquet'te meta olarak tutulan sütunlar ve tipleri. Modele girip girmeyecekleri
# configs/base.yaml → columns.exclude_from_model ile belirlenir.
STRING_META = ["Source IP", "Destination IP"]
INT_META = {"Source Port": "Int32", "Destination Port": "Int32", "Protocol": "Int16", "Inbound": "Int8"}
NON_FEATURE = {LABEL, LABEL_RAW, SOURCE_FILE, DAY}

CANONICAL_LABELS = [
    BENIGN, "DNS", "LDAP", "MSSQL", "NetBIOS", "NTP", "SNMP", "SSDP",
    "UDP", "UDP-Lag", "SYN", "TFTP", "WebDDoS", "PortMap",
]
_ALIASES = {name.lower(): name for name in CANONICAL_LABELS}
_ALIASES.update({"udplag": "UDP-Lag", "udp_lag": "UDP-Lag", "syn": "SYN", "portmap": "PortMap"})


def normalize_label(raw: object) -> str:
    """'DrDoS_DNS' → 'DNS', 'UDPLag' → 'UDP-Lag', 'BENIGN' → 'Benign'. Bilinmeyen değer aynen döner."""
    text = str(raw).strip()
    text = re.sub(r"^drdos_", "", text, flags=re.IGNORECASE)
    return _ALIASES.get(text.lower().replace(" ", ""), text)


def normalize_labels(series: pd.Series) -> pd.Series:
    # Etiketlerin az sayıda farklı değeri var; önce benzersizleri eşleyip sonra yayıyoruz.
    mapping = {value: normalize_label(value) for value in series.dropna().unique()}
    return series.map(mapping).astype("string")


def normalize_columns(columns) -> list[str]:
    """Baş/son boşlukları siler; boşluk silinince çakışan adlara .1, .2 ekler."""
    out: list[str] = []
    seen: dict[str, int] = {}
    for col in columns:
        name = str(col).strip()
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


def feature_candidates(columns, exclude_from_model) -> list[str]:
    """Modele girebilecek sütunlar: meta ve etiket dışındaki her şey (Protocol dahil)."""
    excluded = set(exclude_from_model) | NON_FEATURE
    return [c for c in columns if c not in excluded]


def is_attack(labels: pd.Series) -> pd.Series:
    return labels != BENIGN
