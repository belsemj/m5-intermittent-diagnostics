# Guide de maintenance

Trois opérations courantes : changer un seuil, ajouter une règle, relancer le pipeline.

## Changer un seuil de règle

Tous les seuils vivent dans **`config/thresholds.yaml`** — jamais codés en dur dans le
code (`src/config.py` les charge). Pour, par exemple, rendre R2 moins sensible :

```yaml
r2_inflated:
  ratio: 4            # au lieu de 3
  min_excess_units: 5
  trailing_days: 90
  horizon: 28
```

Puis relancer le diagnostic (étape 5 ci-dessous). Le hash de config est tracé dans
`gold_diagnostics.config_hash`, ce qui permet de savoir avec quels seuils un audit a
été produit. Côté PySpark, répercuter la même valeur dans le dictionnaire de seuils en
tête du notebook `05_diagnostics.py`.

## Ajouter une règle (ex. R4)

1. **Seuils** : ajouter une section dans `config/thresholds.yaml` (ex. `r4_seasonality`).
2. **Règle** : écrire une fonction pure `rule_xxx(features..., seuils) -> (bool, dict)`
   dans `src/diagnostics/rules.py`, sur le modèle de `rule_dormant` / `rule_spike` /
   `rule_inflated` (déclenchée + preuves JSON).
3. **Features** : si la règle a besoin d'un nouvel indicateur d'historique, l'ajouter
   dans `item_features()` de `src/diagnostics/engine.py`.
4. **Moteur** : l'évaluer dans `audit()` et l'insérer dans l'ordre de priorité
   (liste `triggered`), puis l'exposer dans `__init__.py`.
5. **Tests** : ajouter dans `tests/test_diagnostics.py` un cas déclenché et un cas non
   déclenché pour la nouvelle règle.
6. **PySpark** : reproduire la logique dans `notebooks/05_diagnostics.py`.

## Relancer le pipeline

### En local (pandas)
```bash
python -m src.prep
python -m src.segmentation
python -m src.models
python -m src.metrics
python -m src.diagnostics.engine
python -m src.validation
```
Chaque étape écrit sa table dans `data/` et est **idempotente** (réécriture, pas d'ajout).

### Sur Databricks (PySpark/Delta)
Exécuter les notebooks `01`→`06` dans l'ordre. Les tables Delta sont écrites en
`overwrite` ; l'historique reste accessible par time travel
(`DESCRIBE HISTORY <table>` ; `SELECT ... VERSION AS OF <n>`).

### Vérifications
```bash
python -m ruff check .
python -m pytest -q
```

## Changer de magasin

`src/prep.py` est paramétré : `python -m src.prep --store TX_1 --last-train-day 1913`.
Sur Databricks, ajuster le widget `store_id` du notebook `01`. Les tables gold
en aval se recalculent telles quelles.
