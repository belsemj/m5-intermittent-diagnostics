# m5-intermittent-diagnostics

Prévision de la demande intermittente et **audit automatique des prévisions** sur le
jeu de données M5 (magasin `CA_1`). Projet de bureau d'études IA — ENIT.

## Problème

Dans le commerce de détail, environ 80 % des articles se vendent de façon irrégulière
(demande *intermittente* : de longues séries de jours sans vente, coupées par des
ventes isolées). Ces articles sont souvent prévus avec les mêmes méthodes que les
articles réguliers, et les erreurs de prévision sont diagnostiquées à la main, article
par article — lent et peu reproductible.

Ce projet construit une chaîne complète : **préparation → prévision → évaluation →
moteur de règles explicable** qui repère automatiquement les prévisions défaillantes et
en propose la cause probable, le tout **validé par injection de fautes** et restitué
dans un **tableau de bord**.

## Données

- Compétition Kaggle **M5 Forecasting – Accuracy** : `sales_train_evaluation.csv`,
  `calendar.csv`, `sell_prices.csv`.
- Périmètre : magasin **CA_1** (3 049 articles, 3 catégories, 7 départements).
- Train : jours `d_1`–`d_1913`. Test : `d_1914`–`d_1941` (28 jours).
- Après trim des zéros « pas encore listé » : **4 788 267 lignes** (cible de
  reproductibilité).

> Les CSV ne sont **pas** versionnés (voir `.gitignore`). Les placer dans `data/`
> (local) ou dans un volume Databricks (`/Volumes/workspace/default/m5_raw/`).

## Méthode

1. **Préparation** (`src/prep.py`) : large→long, jointure calendrier/prix, trim, split.
2. **Segmentation Syntetos-Boylan** (`src/segmentation.py`) : ADI et CV² par article →
   `smooth` / `erratic` / `intermittent` / `lumpy` / `no_demand`.
3. **Prévision** (`src/models.py`) : 7 modèles sur 28 jours — nulle, naïf, naïf
   saisonnier (7), moyenne mobile 28 j, Croston, Croston SBA, TSB.
4. **Métriques** (`src/metrics.py`) : MAE, MASE, biais (par segment), erreur cumulée.
5. **Diagnostic** (`src/diagnostics/`) : règles **R1 dormant → R3 pic → R2 gonflé**
   (ordre = priorité), cause primaire/secondaire, preuves, impact, sévérité.
6. **Validation** (`src/injectors.py`, `src/validation.py`) : injection de fautes
   connues (graine fixe) → précision, rappel, F1, faux positifs.
7. **Portage PySpark/Delta** (`notebooks/`) : médaillon bronze→silver→gold sur
   Databricks, parité vérifiée avec la version pandas.
8. **Tableau de bord** (`dashboard/`) : 5 pages Streamlit + Plotly.

## Résultats

- **Segmentation** : intermittent 72,1 %, lumpy 17,8 %, smooth 7,6 %, erratic 2,5 %.
  HOBBIES **97,3 %** d'articles intermittents+lumpy vs FOODS **85,6 %** (hypothèse
  confirmée).
- **Prévision (segment intermittent)** : TSB meilleure MAE (**0,805**) ; la prévision
  **nulle** a une MAE compétitive mais un **biais de −100 %** → démonstration du piège
  de la MAE sur l'intermittent.
- **Diagnostic** : **1031** prévisions défaillantes sur **643** articles
  (R1 : 102, R3 : 42, R2 : 887).
- **Validation** (modèle CrostonSBA, graine 7) : R1 F1 **0,94**, R3 F1 **0,99**,
  R2 précision **0,86** / rappel **0,82** ; faux positifs **3,7 %**. Objectifs atteints
  pour les fautes d'amplitude ≥ 3 (rappel 0,89–0,98).
- **Parité PySpark ↔ pandas** : silver 4 788 267 lignes exactes ; métriques < 1e-6 ;
  compteurs de diagnostics identiques.

## Structure

```
config/        thresholds.yaml — tous les seuils des règles
src/           prep · segmentation · models · metrics · injectors · validation · config
  diagnostics/ rules.py (R1/R3/R2) · engine.py (moteur + gold_diagnostics)
notebooks/     01_bronze_silver … 06_sql_controls (PySpark/Delta, Databricks)
dashboard/     app.py + pages/ (tableau de bord Streamlit 5 pages)
tests/         tests unitaires + tests de données (pytest)
reports/       tables de résultats (CSV versionnés)
docs/          MAINTENANCE.md (guide de maintenance)
```

## Démarrage rapide (local, pandas)

```bash
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate sous Windows
pip install -r requirements.txt

python -m src.prep              # -> data/silver_sales_long.parquet
python -m src.segmentation      # -> data/gold_segments.parquet + reports/segment_shares_*.csv
python -m src.models            # -> data/gold_forecasts.parquet
python -m src.metrics           # -> data/gold_metrics.parquet + reports/metrics_by_segment.csv
python -m src.diagnostics.engine  # -> data/gold_diagnostics.parquet + reports/diagnostics_top50.csv
python -m src.validation        # -> data/gold_fault_injection.parquet + reports/validation_metrics.csv

python -m streamlit run dashboard/app.py   # tableau de bord sur http://localhost:8501
```

Qualité : `python -m ruff check .` et `python -m pytest -q`.

## Exécution sur Databricks (PySpark/Delta)

1. Uploader les 3 CSV dans un volume (`/Volumes/workspace/default/m5_raw/`).
2. Cloner ce dépôt en **Git folder**.
3. Exécuter les notebooks dans l'ordre `01` → `06` (compute serverless).
   `statsforecast` s'installe via `%pip install` (notebook 03).

## Reproductibilité (versions)

Python 3.13 (local) / 3.12 (Databricks serverless) · pandas 2.x · pyarrow · PySpark
(Databricks) · **statsforecast 2.1.1** · streamlit · plotly. Les tables Delta gardent
leur historique : `DESCRIBE HISTORY workspace.m5.silver_sales_long` et
`SELECT ... VERSION AS OF <n>` pour le time travel.

## Limites

- Un seul magasin et une seule fenêtre de test : les résultats ne se généralisent pas
  sans réserve.
- Un zéro de vente est ambigu (absence de demande ou rupture de stock) — M5 ne fournit
  pas le stock.
- Les seuils des règles sont fixés à la main puis évalués sur des fautes injectées, non
  sur de vraies erreurs annotées.
- Les petites inflations (amplitude < 3) sont peu détectées par R2 (par construction du
  seuil).

## Jalons

| Version | Contenu |
|---------|---------|
| v0.1 | Préparation des données |
| v0.2 | Segmentation Syntetos-Boylan |
| v0.3 | Modèles et métriques |
| v0.4 | Diagnostics et validation |
| v1.0 | Portage PySpark/Delta, tableau de bord, version finale |

## Licence

MIT — voir `LICENSE`.
