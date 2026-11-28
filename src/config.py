"""Chargement des seuils depuis config/thresholds.yaml.

Aucun seuil n'est codé en dur ailleurs : tout passe par ce module.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "thresholds.yaml"


def load_thresholds(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Lit le YAML des seuils et renvoie un dictionnaire."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_hash(path: str | Path = DEFAULT_CONFIG_PATH) -> str:
    """Empreinte du fichier de config, pour la traçabilité (gold_diagnostics)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
