# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Métriques (PySpark)
# MAGIC
# MAGIC Porte `src/metrics.py` : MAE, MASE, biais (par segment) et erreur cumulée
# MAGIC 28 j, par modèle × segment (cahier §5.3). L'échelle du MASE (MAE du naïf à un
# MAGIC pas sur le train) est calculée avec une **fonction de fenêtre** (`lag`).
# MAGIC Table de sortie : `gold_metrics`. Parité visée avec pandas : écarts < 1e-6 (§4.2.7).

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "m5")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

from pyspark.sql import Window, functions as F

silver = spark.table(f"{catalog}.{schema}.silver_sales_long")
forecasts = spark.table(f"{catalog}.{schema}.gold_forecasts")
segments = spark.table(f"{catalog}.{schema}.gold_segments").select("item_id", "segment")

# COMMAND ----------

# Échelle du MASE : MAE du naïf à un pas sur le train (fenêtre lag ; moyenne ignore le 1er NULL)
w = Window.partitionBy("item_id").orderBy("d_num")
scale = (
    silver.filter(F.col("split") == "train")
    .withColumn("absdiff", F.abs(F.col("sales") - F.lag("sales").over(w)))
    .groupBy("item_id").agg(F.avg("absdiff").alias("scale"))
)

# Prévisions vs réel sur la fenêtre de test
actual = silver.filter(F.col("split") == "test").select(
    "item_id", "d_num", F.col("sales").alias("actual")
)
m = (
    forecasts.join(actual, ["item_id", "d_num"], "left").fillna({"actual": 0})
    .withColumn("err", F.col("forecast") - F.col("actual"))
    .withColumn("abs_err", F.abs(F.col("err")))
    .join(segments, "item_id", "left")
)

# COMMAND ----------

# Métriques par article (MAE, MASE, erreur cumulée)
per_item = (
    m.groupBy("item_id", "model", "segment").agg(
        F.avg("abs_err").alias("mae"),
        F.sum("forecast").alias("sum_fc"),
        F.sum("actual").alias("sum_act"),
    )
    .withColumn("cum_error", F.col("sum_fc") - F.col("sum_act"))
    .join(scale, "item_id", "left")
    .withColumn("mase", F.when(F.col("scale") != 0, F.col("mae") / F.col("scale")))
)

# Niveau segment : MAE sur toutes les lignes, biais = Σerr/Σréel (jamais par article)
level = (
    m.groupBy("model", "segment").agg(
        F.avg("abs_err").alias("mae"),
        F.sum("err").alias("sum_err"),
        F.sum("actual").alias("sum_act"),
    )
    .withColumn("bias", F.when(F.col("sum_act") != 0, F.col("sum_err") / F.col("sum_act")))
)
by_item = per_item.groupBy("model", "segment").agg(
    F.count("*").alias("n_items"),
    F.avg("mase").alias("mase"),
    F.avg(F.abs(F.col("cum_error"))).alias("cum_error_abs_mean"),
)

gold_metrics = (
    level.join(by_item, ["model", "segment"], "outer")
    .select("model", "segment", "n_items", "mae", "mase", "bias", "cum_error_abs_mean")
)
(gold_metrics.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{catalog}.{schema}.gold_metrics"))

# COMMAND ----------

# MAGIC %md ## Résultats (à comparer à `reports/metrics_by_segment.csv` de la version pandas)

# COMMAND ----------

gm = spark.table(f"{catalog}.{schema}.gold_metrics")
display(
    gm.withColumn("mae", F.round("mae", 4))
      .withColumn("mase", F.round("mase", 3))
      .withColumn("bias", F.round("bias", 3))
      .orderBy("segment", "mae")
)

# COMMAND ----------

# MAGIC %md ## Démonstration du piège MAE (intermittent + lumpy)

# COMMAND ----------

trap = gm.filter(F.col("segment").isin("intermittent", "lumpy"))
rank_w = Window.partitionBy("segment").orderBy("mae")
display(
    trap.withColumn("mae_rank", F.rank().over(rank_w))
        .withColumn("mae", F.round("mae", 4)).withColumn("bias", F.round("bias", 3))
        .select("segment", "model", "mae", "mae_rank", "bias")
        .orderBy("segment", "mae")
)
# Attendu : Zero a un biais de -100 % partout, malgré une MAE/MASE compétitive -> piège MAE.
