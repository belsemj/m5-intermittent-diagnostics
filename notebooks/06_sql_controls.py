# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — Requêtes de contrôle (Databricks SQL)
# MAGIC
# MAGIC Agrégations de contrôle qui alimentent le tableau de bord (cahier §4.3) :
# MAGIC répartition des segments par département, nombre d'articles sans vente depuis
# MAGIC 90 jours, part de zéros par mois.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "m5")
spark.sql(f"USE {dbutils.widgets.get('catalog')}.{dbutils.widgets.get('schema')}")

# COMMAND ----------

# MAGIC %md ## 1. Répartition des segments par département

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT dept_id, segment, count(*) AS n_items, sum(train_volume) AS volume
# MAGIC FROM gold_segments
# MAGIC GROUP BY dept_id, segment
# MAGIC ORDER BY dept_id, segment

# COMMAND ----------

# MAGIC %md ## 2. Articles sans vente depuis 90 jours (candidats « dormant »)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   count(*) AS n_articles,
# MAGIC   sum(CASE WHEN days_since_last_sale >= 90 OR days_since_last_sale IS NULL
# MAGIC            THEN 1 ELSE 0 END) AS n_sans_vente_90j
# MAGIC FROM gold_segments

# COMMAND ----------

# MAGIC %md ## 3. Part de zéros par mois (intermittence dans le temps)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   date_format(date, 'yyyy-MM') AS mois,
# MAGIC   round(avg(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END), 3) AS part_zeros,
# MAGIC   count(*) AS n_lignes
# MAGIC FROM silver_sales_long
# MAGIC GROUP BY mois
# MAGIC ORDER BY mois

# COMMAND ----------

# MAGIC %md
# MAGIC Ces trois requêtes seront reprises telles quelles dans le tableau de bord (S7).
# MAGIC Rappel time travel : `DESCRIBE HISTORY gold_segments;` pour voir les versions Delta.
