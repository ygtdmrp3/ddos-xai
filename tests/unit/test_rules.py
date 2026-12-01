"""G2.9 yardımcıları: kural anahtarı, SHAP gerekçesi, süreli engelleme benzetimi ve kural metni."""
from __future__ import annotations

import numpy as np

from ddosxai.rules import format_ip_rule, rule_key, simulate_blocking, top_contributions


def test_rule_key_uses_reflection_port_only_for_udp_service_ports():
    assert rule_key(17, 389, "10.0.0.7") == ("yansima", "udp:389")
    assert rule_key(6, 389, "10.0.0.7") == ("kaynak_ip", "10.0.0.7")       # TCP: doğrudan taşkın
    assert rule_key(17, 5555, "10.0.0.7") == ("kaynak_ip", "10.0.0.7")     # hizmet portu değil


def test_top_contributions_lists_strongest_attack_evidence_first():
    names = ["a", "b", "c", "d"]
    top = top_contributions(np.array([0.5, -2.0, 1.5, 0.1]), np.array([10.0, 20.0, 30.0, 40.0]), names, k=3)
    assert [t[0] for t in top] == ["c", "a", "d"]  # 'saldırı' yönündeki (artı) katkılar
    assert top[0] == ("c", 30.0, 1.5)


def _flows():
    # A: saldırgan, 0–9. saniyede 10 akış, hepsi 'saldırı'. B: normal kaynak, 10 akış, yalnız ilki 'saldırı'.
    ts = np.concatenate([np.arange(10), np.arange(10) + 0.5]).astype(float)
    key = np.array(["A"] * 10 + ["B"] * 10, dtype=object)
    pred = np.array([1] * 10 + [1] + [0] * 9)
    return ts, key, pred


def test_blocking_starts_after_enough_evidence_and_spares_mostly_clean_sources():
    ts, key, pred = _flows()
    dropped, activated = simulate_blocking(ts, key, pred, min_flags=3, min_share=0.5, timeout=100.0)
    assert dropped[:3].sum() == 0 and dropped[3:10].all()  # üçüncü karardan sonra A'nın akışları düşer
    assert not dropped[10:].any() and set(activated) == {"A"}  # B'nin 'saldırı' payı %10: engellenmez


def test_single_false_alarm_blocks_a_source_when_no_evidence_is_required():
    ts, key, pred = _flows()
    dropped, activated = simulate_blocking(ts, key, pred, min_flags=1, min_share=0.0, timeout=100.0)
    assert set(activated) == {"A", "B"} and dropped[11:].all()  # tek yanlış karar B'nin sonraki akışlarını keser


def test_block_expires_after_timeout():
    ts, key, pred = _flows()
    dropped, _ = simulate_blocking(ts, key, np.where(np.arange(20) == 10, 1, 0), min_flags=1, min_share=0.0,
                                   timeout=2.5)
    assert dropped[11:13].all() and not dropped[13:].any()  # B 0,5. sn'de engellenir; kural 3. sn'de düşer


def test_ip_rule_text_is_timed_and_carries_a_short_shap_comment():
    top = [("Bwd Packets/s", 0.0, 2.91), ("Avg Fwd Segment Size", 1440.0, 2.05), ("Init_Win_bytes_forward", -1.0, 1.38)]
    text = format_ip_rule("172.16.0.5", top, n_flagged=88731, mean_p=0.99, model="xgb", timeout=300)
    assert text.startswith("ipset add ddosxai_engel 172.16.0.5 timeout 300 comment ")
    comment = text.split('comment "', 1)[1].rsplit('"', 1)[0]
    assert len(comment) <= 255 and "Bwd Packets/s=0 +2.91" in comment and comment.isascii()
