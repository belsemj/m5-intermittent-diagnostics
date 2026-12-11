# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Bronze & Silver (M5, magasin CA_1)
# MAGIC
# MAGIC Portage PySpark/Delta du pipeline de préparation (cahier §4).
# MAGIC
# MAGIC - **Bronze** : les 3 CSV M5 bruts convertis en tables Delta, sans modification.
# MAGIC - **Silver** : `silver_sales_long` — large→long (`unpivot`), jointure calendrier,
# MAGIC   trim des zéros « pas encore listé » (jointure prix), colonne `split`.
# MAGIC
# MAGIC Idempotent (`overwrite`), paramétré par widgets. Parité visée avec la version
# MAGIC pandas : **4 788 267 lignes** pour CA_1 (cahier §2.3).

# COMMAND ----------

dbutils.widgets.text("store_id", "CA_1")
dbutils.widgets.text("last_train_day", "1913")
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "m5")
dbutils.widgets.text("raw_path", "/Volumes/workspace/default/m5_raw")

store_id = dbutils.widgets.get("store_id")
last_train_day = int(dbutils.widgets.get("last_train_day"))
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
raw_path = dbutils.widgets.get("raw_path")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
print(f"Magasin {store_id} | dernier jour train d_{last_train_day} | cible {catalog}.{schema}")

# COMMAND ----------

# MAGIC %md ## Bronze — CSV bruts → Delta

# COMMAND ----------

bronze = {
    "bronze_sales": "sales_train_evaluation.csv",
    "bronze_calendar": "calendar.csv",
    "bronze_prices": "sell_prices.csv",
}
for table, filename in bronze.items():
    df = spark.read.option("header", True).option("inferSchema", True).csv(f"{raw_path}/{filename}")
    (df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
       .saveAsTable(f"{catalog}.{schema}.{table}"))
    print(f"{table:<16} {df.count():>10,} lignes, {len(df.columns)} colonnes")

# COMMAND ----------

# MAGIC %md ## Silver — `silver_sales_long`

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import ShortType

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CAL_COLS = ["d", "date", "wm_yr_wk", "event_name_1", "event_type_1", "snap_CA"]

sales = spark.table(f"{catalog}.{schema}.bronze_sales").filter(F.col("store_id") == store_id)
day_cols = [c for c in sales.columns if c.startswith("d_")]

# large -> long (sans collect ni toPandas sur la table complète — cahier §4.2.1)
long = sales.unpivot(ids=ID_COLS, values=day_cols, variableColumnName="d", valueColumnName="sales")
long = (long.withColumn("d_num", F.regexp_replace("d", "^d_", "").cast("int"))
            .withColumn("sales", F.col("sales").cast(ShortType())))        # ShortType (§4.2.4)

# jointure calendrier (date, semaine, événements, SNAP Californie)
calendar = spark.table(f"{catalog}.{schema}.bronze_calendar").select(*CAL_COLS)
long = long.join(calendar, on="d", how="left").withColumn("date", F.to_date("date"))  # DateType

# trim « pas encore listé » : jointure interne avec les prix -> retire les jours sans prix
prices = spark.table(f"{catalog}.{schema}.bronze_prices")
long = long.join(prices, on=["store_id", "item_id", "wm_yr_wk"], how="inner")

# split train / test
long = long.withColumn(
    "split", F.when(F.col("d_num") <= last_train_day, F.lit("train")).otherwise(F.lit("test"))
)

(long.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
     .saveAsTable(f"{catalog}.{schema}.silver_sales_long"))

# COMMAND ----------

# MAGIC %md ## Contrôle de parité avec la version pandas

# COMMAND ----------

silver = spark.table(f"{catalog}.{schema}.silver_sales_long")
n_rows = silver.count()
n_items = silver.select("item_id").distinct().count()
print(f"silver_sales_long : {n_rows:,} lignes | {n_items} articles")

if store_id == "CA_1":
    expected = 4_788_267  # cible de reproductibilité pandas (cahier §2.3)
    assert n_rows == expected, f"Parité KO : {n_rows:,} != {expected:,}"
    print("✓ Parité exacte avec la version pandas (4 788 267 lignes)")

display(silver.groupBy("split").count().orderBy("split"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Time travel Delta
# MAGIC Chaque `overwrite` crée une nouvelle version de la table. Pour retrouver un état antérieur :
# MAGIC ```sql
# MAGIC DESCRIBE HISTORY workspace.m5.silver_sales_long;
# MAGIC SELECT count(*) FROM workspace.m5.silver_sales_long VERSION AS OF 0;
# MAGIC ```
# MAGIC Le notebook est **idempotent** : le relancer écrase les tables sans dupliquer de données.
