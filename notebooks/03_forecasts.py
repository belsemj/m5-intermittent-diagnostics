# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Prévisions (PySpark + statsforecast via `applyInPandas`)
# MAGIC
# MAGIC Porte `src/models.py` : chaque article est prévu sur 28 jours par 7 modèles
# MAGIC (nulle, naïf, naïf saisonnier, moyenne mobile 28 j, Croston, SBA, TSB), en
# MAGIC distribuant les modèles statsforecast par `groupBy("item_id").applyInPandas(...)`
# MAGIC — un article par tâche (cahier §4.2.3). Sortie : `gold_forecasts`.
# MAGIC
# MAGIC ⚠️ **Première cellule = installation de statsforecast.** Si elle échoue (accès
# MAGIC réseau restreint en Free Edition), c'est le repli du cahier §3 : on garde les
# MAGIC prévisions locales (pandas) et on saute ce notebook.

# COMMAND ----------

# MAGIC %pip install statsforecast
# MAGIC %restart_python

# COMMAND ----------

from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "m5")
dbutils.widgets.text("last_train_day", "1913")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
last_train_day = int(dbutils.widgets.get("last_train_day"))
HORIZON = 28

OUT_SCHEMA = "item_id string, d_num int, model string, forecast double"

# COMMAND ----------

def forecast_group(pdf):
    """Prévoit un article (reçu en pandas) avec les 7 modèles, horizon 28 j."""
    import pandas as pd
    from statsforecast import StatsForecast
    from statsforecast.models import (
        TSB, CrostonClassic, CrostonSBA, Naive, SeasonalNaive, WindowAverage,
    )

    item = pdf["item_id"].iloc[0]
    tr = pdf.sort_values("d_num")
    sf_df = pd.DataFrame(
        {"unique_id": item, "ds": tr["d_num"].to_numpy(), "y": tr["sales"].to_numpy()}
    )
    models = [
        Naive(), SeasonalNaive(season_length=7), WindowAverage(window_size=28),
        CrostonClassic(), CrostonSBA(), TSB(alpha_d=0.1, alpha_p=0.1),
    ]
    sf = StatsForecast(models=models, freq=1, n_jobs=1)
    wide = sf.forecast(df=sf_df, h=28)
    long = wide.melt(id_vars=["unique_id", "ds"], var_name="model", value_name="forecast")

    last = int(tr["d_num"].max())
    zero = pd.DataFrame(
        {"unique_id": item, "ds": range(last + 1, last + 29), "model": "Zero", "forecast": 0.0}
    )
    out = pd.concat([long, zero], ignore_index=True).rename(
        columns={"unique_id": "item_id", "ds": "d_num"}
    )
    out["forecast"] = out["forecast"].astype("float64")
    return out[["item_id", "d_num", "model", "forecast"]]


train = (
    spark.table(f"{catalog}.{schema}.silver_sales_long")
    .filter(F.col("split") == "train")
    .select("item_id", "d_num", "sales")
)
fc = train.groupBy("item_id").applyInPandas(forecast_group, schema=OUT_SCHEMA)
fc = fc.withColumn("origin", F.lit(last_train_day))

(fc.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
   .saveAsTable(f"{catalog}.{schema}.gold_forecasts"))

# COMMAND ----------

# MAGIC %md ## Résumé

# COMMAND ----------

gold = spark.table(f"{catalog}.{schema}.gold_forecasts")
n_items = gold.select("item_id").distinct().count()
models = sorted(r["model"] for r in gold.select("model").distinct().collect())
print(f"{gold.count():,} prévisions | {n_items} articles × {len(models)} modèles × {HORIZON} j")
print("modèles :", ", ".join(models))
display(gold.filter(F.col("d_num") == last_train_day + 1).groupBy("model")
            .agg(F.round(F.avg("forecast"), 4).alias("prevision_moyenne_j1")).orderBy("model"))
