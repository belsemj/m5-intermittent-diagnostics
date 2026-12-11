# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Segmentation Syntetos-Boylan (PySpark)
# MAGIC
# MAGIC Porte `src/segmentation.py` vers Spark : ADI, CV² et jours depuis la dernière
# MAGIC vente par article, sur la période d'apprentissage (cahier §4.2.2, §5.1).
# MAGIC
# MAGIC Table de sortie : `gold_segments`. Parité visée avec pandas : **écart de
# MAGIC segmentation de 0 article** (§4.2.7) ; on vérifie l'hypothèse HOBBIES > FOODS.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "m5")
dbutils.widgets.text("last_train_day", "1913")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
last_train_day = int(dbutils.widgets.get("last_train_day"))

ADI_THRESHOLD = 1.32
CV2_THRESHOLD = 0.49
SHORT_SERIES_DAYS = 365

# COMMAND ----------

from pyspark.sql import functions as F

train = spark.table(f"{catalog}.{schema}.silver_sales_long").filter(F.col("split") == "train")

# Agrégats par article (jours, volume, dernier jour de vente)
base = train.groupBy("item_id").agg(
    F.first("dept_id").alias("dept_id"),
    F.first("cat_id").alias("cat_id"),
    F.first("store_id").alias("store_id"),
    F.count("*").alias("n_days"),
    F.sum("sales").alias("train_volume"),
    F.max(F.when(F.col("sales") > 0, F.col("d_num"))).alias("last_sale_day"),
)

# Statistiques sur les ventes non nulles (écart-type population -> ddof=0, comme pandas)
nz = train.filter(F.col("sales") > 0).groupBy("item_id").agg(
    F.count("*").alias("n_pos"),
    F.avg("sales").alias("mean_nz"),
    F.stddev_pop("sales").alias("std_nz"),
)

seg = base.join(nz, on="item_id", how="left").fillna({"n_pos": 0})
seg = (
    seg.withColumn("adi", F.when(F.col("n_pos") > 0, F.col("n_days") / F.col("n_pos")))
       .withColumn("cv2", (F.col("std_nz") / F.col("mean_nz")) ** 2)
       .withColumn(
           "days_since_last_sale",
           F.when(F.col("last_sale_day").isNotNull(), F.lit(last_train_day) - F.col("last_sale_day")),
       )
)

# Classification Syntetos-Boylan (seuils ADI 1.32 / CV² 0.49)
seg = seg.withColumn(
    "segment",
    F.when(F.col("adi").isNull(), "no_demand")
     .when(F.col("adi") < ADI_THRESHOLD,
           F.when(F.col("cv2") < CV2_THRESHOLD, "smooth").otherwise("erratic"))
     .otherwise(F.when(F.col("cv2") < CV2_THRESHOLD, "intermittent").otherwise("lumpy")),
).withColumn("short_series", F.col("n_days") < SHORT_SERIES_DAYS)

seg = seg.drop("mean_nz", "std_nz", "last_sale_day")
(seg.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{catalog}.{schema}.gold_segments"))

# COMMAND ----------

# MAGIC %md ## Parts par segment et contrôle de parité

# COMMAND ----------

gold = spark.table(f"{catalog}.{schema}.gold_segments")
total = gold.count()
print(f"{total} articles segmentés\n")

shares = (
    gold.groupBy("segment")
    .agg(F.count("*").alias("n_items"), F.sum("train_volume").alias("volume"))
    .withColumn("pct_items", F.round(F.col("n_items") / total * 100, 1))
    .orderBy(F.desc("n_items"))
)
display(shares)

# COMMAND ----------

# MAGIC %md ## Hypothèse : HOBBIES plus intermittent que FOODS (à comparer à la version pandas S2)

# COMMAND ----------

by_cat = (
    gold.withColumn("is_interm", F.col("segment").isin("intermittent", "lumpy"))
    .groupBy("cat_id")
    .agg(
        F.count("*").alias("n_items"),
        F.round(F.avg(F.col("is_interm").cast("double")) * 100, 1).alias("pct_intermittent"),
        F.round(F.median("adi"), 2).alias("adi_median"),
    )
    .orderBy(F.desc("pct_intermittent"))
)
display(by_cat)
# Attendu (parité S2 pandas) : HOBBIES ~97.3 % vs FOODS ~85.6 % d'articles intermittents+lumpy
