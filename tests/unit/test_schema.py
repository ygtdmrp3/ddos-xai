import pandas as pd
import pytest

from ddosxai.data import schema
from ddosxai.synth import HEADER


@pytest.mark.parametrize("raw, expected", [
    ("DrDoS_DNS", "DNS"), ("DrDoS_NetBIOS", "NetBIOS"), ("BENIGN", "Benign"), ("Syn", "SYN"),
    ("UDP-lag", "UDP-Lag"), ("UDPLag", "UDP-Lag"), ("Portmap", "PortMap"), ("WebDDoS", "WebDDoS"),
    (" TFTP ", "TFTP"), ("DrDoS_SSDP", "SSDP"),
])
def test_label_normalization(raw, expected):
    assert schema.normalize_label(raw) == expected


def test_unknown_label_is_kept_verbatim():
    assert schema.normalize_label("Label") == "Label"
    assert "Label" not in schema.CANONICAL_LABELS


def test_column_normalization_strips_and_dedupes():
    cols = schema.normalize_columns([" Source IP", "Fwd Header Length", " Fwd Header Length"])
    assert cols == ["Source IP", "Fwd Header Length", "Fwd Header Length.1"]


def test_synthetic_header_matches_real_layout():
    # Gerçek CIC-DDoS2019 CSV'lerinde 88 sütun var.
    assert len(HEADER) == 88
    assert HEADER[-1].strip() == "Label" and HEADER[-2].strip() == "Inbound"


def test_feature_candidates_exclude_ids_and_labels():
    cols = ["Source IP", "Timestamp", "Protocol", "Flow Duration", "Label", "label_raw", "source_file", "day"]
    out = schema.feature_candidates(cols, ["Source IP", "Timestamp"])
    assert out == ["Protocol", "Flow Duration"]


def test_normalize_labels_series():
    s = pd.Series(["DrDoS_LDAP", "BENIGN", "UDPLag"])
    assert schema.normalize_labels(s).tolist() == ["LDAP", "Benign", "UDP-Lag"]


def test_synthetic_generator_never_overwrites_real_data(tmp_path):
    import pytest

    from ddosxai.synth import SYNTHETIC_MAX_BYTES, make_day_zip

    real = tmp_path / "CSV-01-12.zip"
    with open(real, "wb") as fh:
        fh.truncate(SYNTHETIC_MAX_BYTES + 1)
    with pytest.raises(FileExistsError):
        make_day_zip("01-12", tmp_path)
    assert real.stat().st_size == SYNTHETIC_MAX_BYTES + 1
