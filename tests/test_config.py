"""Vérifie que la configuration des seuils se charge et contient les règles attendues."""
from src.config import config_hash, load_thresholds


def test_thresholds_load():
    cfg = load_thresholds()
    assert {"r1_dormant", "r2_inflated", "r3_spike"} <= set(cfg)


def test_r1_keys():
    cfg = load_thresholds()
    assert cfg["r1_dormant"]["window_days"] == 90
    assert cfg["r1_dormant"]["min_forecast_units"] == 1


def test_config_hash_is_stable():
    assert config_hash() == config_hash()
    assert len(config_hash()) == 12
