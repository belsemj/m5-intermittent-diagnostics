# m5-intermittent-diagnostics

Prévision de la demande intermittente et **audit automatique des prévisions**
sur le jeu de données M5 (magasin `CA_1`).

Projet de bureau d'études IA — ENIT.

## Problème

Dans le commerce de détail, ~80 % des articles se vendent de façon irrégulière
(demande intermittente). Ils sont souvent prévus avec les mêmes méthodes que les
articles réguliers, et les erreurs de prévision sont diagnostiquées à la main.
Ce projet construit une chaîne complète : préparation → prévision → évaluation →
**moteur de règles explicable** qui repère les prévisions défaillantes et en
propose la cause, validé par injection de fautes et restitué dans un tableau de bord.

## Données

- Compétition Kaggle **M5 Forecasting – Accuracy** (`sales_train_evaluation.csv`,
  `calendar.csv`, `sell_prices.csv`).
- Périmètre : magasin **CA_1** (3 049 articles).
- Train : jours `d_1`–`d_1913`. Test : `d_1914`–`d_1941` (28 jours).

> Les CSV ne sont **pas** versionnés (voir `.gitignore`). Les placer dans `data/`.

## Structure

```
config/        thresholds.yaml — tous les seuils des règles
src/           prep.py, segmentation, modèles, métriques
  diagnostics/ moteur de règles R1/R2/R3 (+R4 option)
tests/         tests unitaires et tests de données (pytest)
notebooks/     01_prep, 02_segmentation, 03_forecast, ...
reports/       graphiques exportés, rapport
```

## Démarrage rapide

```bash
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate sous Windows
pip install -r requirements.txt
pytest -q          # tests
ruff check .       # style
```

Objectif de reproductibilité : cloner le dépôt, suivre ce README et reproduire la
segmentation en moins de 30 minutes.

## Jalons

| Version | Contenu |
|---|---|
| v0.1 | Préparation des données |
| v0.2 | Segmentation Syntetos-Boylan |
| v0.3 | Modèles et métriques |
| v0.4 | Diagnostics et validation |
| v1.0 | Tableau de bord, rapport, version finale |

## Licence

MIT — voir `LICENSE`.
