# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Moteur de diagnostic (PySpark)
# MAGIC
# MAGIC Porte `src/diagnostics/` : règles **R1 → R3 → R2** appliquées aux prévisions,
# MAGIC avec cause primaire/secondaire, preuves JSON, impact en unités et sévérité par
# MAGIC terciles (cahier §6). Features d'historique calculées par agrégations/fenêtres.
# MAGIC Table de sortie : `gold_diagnostics` (un enregistrement par règle déclenchée).
# MAGIC Parité visée avec pandas (S4) : R1≈102, R3≈42, R2≈887, ~1031 diagnostics.

# COMMAND ----------

import hashlib
import json
from datetime import UTC, datetime

from pyspark.sql import Window, functions as F

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "m5")
dbutils.widgets.text("last_train_day", "1913")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
last = int(dbutils.widgets.get("last_train_day"))

# Seuils (miroir de config/thresholds.yaml)
R1 = {"window_days": 90, "min_forecast_units": 1}
R2 = {"ratio": 3, "min_excess_units": 5, "trailing_days": 90, "horizon": 28}
R3 = {"lookback_days": 56, "multiplier": 5, "min_units": 10, "ref_percentile": 90}
CONFIG_HASH = hashlib.sha256(json.dumps({"r1": R1, "r2": R2, "r3": R3}).encode()).hexdigest()[:12]
RUN_TS = datetime.now(UTC).isoformat(timespec="seconds")

silver = spark.table(f"{catalog}.{schema}.silver_sales_long")
forecasts = spark.table(f"{catalog}.{schema}.gold_forecasts")
train = silver.filter(F.col("split") == "train")

# COMMAND ----------

# MAGIC %md ## Features d'historique par article (indépendantes du modèle)

# COMMAND ----------

# R1 — ventes sur la fenêtre récente
sales_last_window = (
    train.filter(F.col("d_num") > last - R1["window_days"])
    .groupBy("item_id").agg(F.sum("sales").alias("sales_last_window"))
)
# R2 — rythme récent
rate_recent = (
    train.filter(F.col("d_num") > last - R2["trailing_days"])
    .groupBy("item_id").agg(F.avg("sales").alias("rate_recent"))
)
# R3 — pic dans les 56 derniers jours vs P90 des ventes non nulles antérieures
peak = (
    train.filter(F.col("d_num") > last - R3["lookback_days"])
    .groupBy("item_id").agg(F.max("sales").alias("peak"))
)
ref = (
    train.filter((F.col("d_num") <= last - R3["lookback_days"]) & (F.col("sales") > 0))
    .groupBy("item_id").agg(F.expr("percentile(sales, 0.9)").alias("ref_p90"))
)
r3 = (
    peak.join(ref, "item_id", "left").fillna({"ref_p90": 0.0})
    .withColumn("threshold", F.col("ref_p90") * R3["multiplier"])
    .withColumn("r3_t", (F.col("peak") > F.col("threshold")) & (F.col("peak") >= R3["min_units"]))
    .withColumn("r3_ev", F.to_json(F.struct(
        F.round("peak", 4).alias("peak_value"),
        F.round("ref_p90", 4).alias("ref_p90"),
        F.round("threshold", 4).alias("threshold"))))
)

# COMMAND ----------

# MAGIC %md ## Σ prévision, impact, et évaluation des règles

# COMMAND ----------

sums = forecasts.groupBy("item_id", "model").agg(F.sum("forecast").alias("sum_forecast"))
actual = silver.filter(F.col("split") == "test").select(
    "item_id", "d_num", F.col("sales").alias("actual"))
impact = (
    forecasts.join(actual, ["item_id", "d_num"], "left").fillna({"actual": 0})
    .withColumn("abs_err", F.abs(F.col("forecast") - F.col("actual")))
    .groupBy("item_id", "model").agg(F.sum("abs_err").alias("impact_units"))
)

df = (
    sums.join(sales_last_window, "item_id", "left")
        .join(rate_recent, "item_id", "left")
        .join(r3.select("item_id", "r3_t", "r3_ev"), "item_id", "left")
        .join(impact, ["item_id", "model"], "left")
        .fillna({"sales_last_window": 0, "rate_recent": 0.0, "impact_units": 0.0, "r3_t": False})
)

# R1 — dormant
df = df.withColumn(
    "r1_t", (F.col("sales_last_window") == 0) & (F.col("sum_forecast") > R1["min_forecast_units"])
).withColumn("r1_ev", F.to_json(F.struct(
    F.col("sales_last_window").cast("double").alias("sales_last_window"),
    F.lit(R1["window_days"]).alias("window_days"),
    F.round("sum_forecast", 4).alias("sum_forecast_28d"))))

# R2 — demande gonflée
df = (
    df.withColumn("baseline", F.col("rate_recent") * R2["horizon"])
      .withColumn("r2_thr", F.lit(R2["ratio"]) * F.greatest(F.col("baseline"), F.lit(1.0)))
      .withColumn("excess", F.col("sum_forecast") - F.col("baseline"))
      .withColumn("r2_t", (F.col("sum_forecast") > F.col("r2_thr")) &
                          (F.col("excess") >= R2["min_excess_units"]))
      .withColumn("r2_ev", F.to_json(F.struct(
          F.round("rate_recent", 6).alias("rate_recent"),
          F.round("baseline", 4).alias("baseline_horizon"),
          F.round("sum_forecast", 4).alias("sum_forecast_28d"),
          F.round("r2_thr", 4).alias("threshold"),
          F.round("excess", 4).alias("excess_units"))))
)

# COMMAND ----------

# MAGIC %md ## Règles déclenchées -> gold_diagnostics (cause primaire = 1re dans l'ordre R1,R3,R2)

# COMMAND ----------

rules = F.array_compact(F.array(
    F.when(F.col("r1_t"), F.struct(F.lit("R1").alias("rule_id"), F.col("r1_ev").alias("evidence"), F.lit(1).alias("ord"))),
    F.when(F.col("r3_t"), F.struct(F.lit("R3").alias("rule_id"), F.col("r3_ev").alias("evidence"), F.lit(2).alias("ord"))),
    F.when(F.col("r2_t"), F.struct(F.lit("R2").alias("rule_id"), F.col("r2_ev").alias("evidence"), F.lit(3).alias("ord"))),
))
d = (
    df.withColumn("r", F.explode(rules))
    .select("item_id", "model", "impact_units",
            F.col("r.rule_id").alias("rule_id"), F.col("r.evidence").alias("evidence"),
            F.col("r.ord").alias("ord"))
)
d = d.withColumn("is_primary", F.row_number().over(
    Window.partitionBy("item_id", "model").orderBy("ord")) == 1)
d = d.withColumn("sev_tile", F.ntile(3).over(Window.orderBy("impact_units"))).withColumn(
    "severity", F.element_at(F.array(F.lit("faible"), F.lit("moyenne"), F.lit("élevée")), F.col("sev_tile")))

diag = (
    d.withColumn("origin", F.lit(last))
     .withColumn("run_ts", F.lit(RUN_TS)).withColumn("config_hash", F.lit(CONFIG_HASH))
     .select("item_id", "origin", "model", "rule_id", "is_primary",
             "evidence", F.round("impact_units", 4).alias("impact_units"),
             "severity", "run_ts", "config_hash")
)
(diag.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
     .saveAsTable(f"{catalog}.{schema}.gold_diagnostics"))

# COMMAND ----------

# MAGIC %md ## Contrôle (à comparer à la version pandas S4 : R1≈102, R3≈42, R2≈887)

# COMMAND ----------

gd = spark.table(f"{catalog}.{schema}.gold_diagnostics")
print(f"{gd.count()} diagnostics | {gd.select('item_id').distinct().count()} articles concernés")
display(
    gd.groupBy("rule_id").agg(
        F.count("*").alias("total"),
        F.sum(F.col("is_primary").cast("int")).alias("primaires"),
    ).orderBy("rule_id")
)
