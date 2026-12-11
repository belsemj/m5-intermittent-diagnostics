# Changelog

Toutes les modifications notables de ce projet sont consignées ici.
Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/).

## [Non publié] — vers v1.0

### Ajouté
- Portage PySpark/Delta sur Databricks : notebooks `01`→`06` (bronze→silver→gold,
  `applyInPandas` pour statsforecast, requêtes SQL de contrôle). Parité vérifiée avec
  la version pandas (silver 4 788 267 lignes ; métriques < 1e-6 ; diagnostics identiques).
- Tableau de bord Streamlit 5 pages (`dashboard/`) : vue d'ensemble, segmentation,
  précision, diagnostics, fiche article.
- Guide de maintenance (`docs/MAINTENANCE.md`), README complet.
- Exclusion des notebooks Databricks du lint ruff.

## [v0.4] — diagnostics et validation
### Ajouté
- Moteur de diagnostic `src/diagnostics/` : règles R1 (dormant), R3 (pic), R2 (gonflé),
  ordre d'évaluation R1→R3→R2, cause primaire/secondaire, table `gold_diagnostics`.
- Validation par injection de fautes `src/injectors.py`, `src/validation.py` :
  précision, rappel, F1 par règle, taux de faux positifs, rappel par amplitude,
  matrice de confusion (`reports/validation_metrics.csv`).

## [v0.3] — modèles et métriques
### Ajouté
- `src/models.py` : 7 modèles de prévision (nulle, naïf, naïf saisonnier, moyenne
  mobile 28 j, Croston, Croston SBA, TSB), horizon 28 jours.
- `src/metrics.py` : MAE, MASE, biais par segment, erreur cumulée
  (`reports/metrics_by_segment.csv`) ; démonstration du piège MAE.

## [v0.2] — segmentation
### Ajouté
- `src/segmentation.py` : classification Syntetos-Boylan (ADI/CV²),
  `gold_segments`, parts par segment (`reports/segment_shares_*.csv`).
- Confirmation de l'hypothèse HOBBIES plus intermittent que FOODS.
### Corrigé
- `.gitignore` : exception `!reports/*.csv` pour versionner les tables de résultats.

## [v0.1] — préparation des données
### Ajouté
- `src/prep.py` : préparation M5 (large→long, calendrier, trim, split) —
  4 788 267 lignes pour CA_1.
- Structure du dépôt, `config/thresholds.yaml` + `src/config.py`,
  CI GitHub Actions (ruff + pytest), licence MIT.
### Corrigé
- `pyproject.toml` : `pythonpath = ["."]` pour que pytest trouve le module `src`.
