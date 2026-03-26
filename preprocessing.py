# ===========================================================
# Author: HongHa_NgocHai
# Big Data Project - Spark + Hadoop HDFS
# Purpose: Create Spark Session + Preprocess JSONL dataset
# ===========================================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_replace, to_timestamp, when

spark = (
    SparkSession.builder
        .appName("MoviesReviewProcessing_HongHa_NgocHai")
        .master("spark://spark-master:7077")
        .config("spark.executor.memory", "4g")
        .config("spark.executor.cores", "2")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
)

print("🔥 Spark session created successfully (HongHa_NgocHai)")

input_path = "hdfs://namenode:9000/data/input/Movies_and_TV.jsonl"
df = spark.read.json(input_path)
print("✅ Loaded dataset successfully from HDFS")

df_clean = (
    df.dropDuplicates(["user_id", "asin", "timestamp"])
      .dropna(subset=["text", "rating"])
      .withColumn("rating", col("rating").cast("int"))
      .withColumn("helpful_vote", col("helpful_vote").cast("int"))
      .filter(col("rating").between(1, 5))
)

df_clean = (
    df_clean
      .withColumn("text", lower(col("text")))
      .withColumn("text", regexp_replace(col("text"), r"http\S+", ""))
      .withColumn("text", regexp_replace(col("text"), r"[^a-zA-Z0-9\s]", ""))
      .withColumn("text", regexp_replace(col("text"), r"\s+", " "))
)

df_clean = df_clean.withColumn("date", to_timestamp(col("timestamp")))
df_clean = df_clean.withColumn("label", when(col("rating") >= 4, 1).otherwise(0))

print("✅ Data cleaned and processed successfully")

output_path = "hdfs://namenode:9000/data/output/cleaned_reviews"
df_clean.write.mode("overwrite").json(output_path)

print("🎉 DONE! Cleaned dataset saved to:", output_path)
