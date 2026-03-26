import json, re, time
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType, StringType, ArrayType
from pyspark.ml import PipelineModel

# ============================================================
# 1️⃣ KHỞI TẠO SPARK SESSION
# ============================================================
spark = (
    SparkSession.builder
    .appName("PredictHelpfulSpark")
    .getOrCreate()
)
print("🚀 Spark session started")

# ============================================================
# 2️⃣ LOAD MÔ HÌNH ĐÃ TRAIN TỪ HDFS
# ============================================================
model_path = "hdfs://namenode:9000/data/models/sentiment_model"
model = PipelineModel.load(model_path)
print("✅ Model loaded from:", model_path)

# ============================================================
# 3️⃣ ĐỌC DỮ LIỆU TEST TỪ HDFS
# ============================================================
test_path = "hdfs://namenode:9000/data/test/AmazonReview.jsonl"
print("📥 Reading test data from:", test_path)
test_df = spark.read.json(test_path)
print("✅ Loaded test data:", test_df.count(), "rows")

# ============================================================
# 4️⃣ HÀM TRÍCH XUẤT 15 ĐẶC TRƯNG THỦ CÔNG
# ============================================================
def extract_features(title, text):
    s = text.lower() if text else ""
    t = title.lower() if title else ""
    words = re.findall(r"\b\w+\b", s)
    word_count = len(words)
    char_count = len(s)
    avg_word_length = sum(len(w) for w in words)/word_count if word_count else 0
    question_count = s.count("?")
    exclaim_count = s.count("!")
    upper_ratio = sum(1 for ch in text if ch.isupper())/len(text) if text else 0
    unique_ratio = len(set(words))/word_count if word_count else 0
    s_low = s
    return [
        word_count, char_count, avg_word_length, question_count, exclaim_count,
        upper_ratio, unique_ratio,
        int("thank" in s_low),
        int("refund" in s_low),
        int("disappoint" in s_low or "boring" in s_low),
        int("love" in s_low or "amazing" in s_low),
        int("hate" in s_low),
        len(t), t.count("!"), t.count("?")
    ]

feature_names = [
    "word_count","char_count","avg_word_length","question_count","exclaim_count",
    "uppercase_ratio","unique_word_ratio","has_thanks","has_refund","has_disappointed",
    "has_love","has_hate","title_len","title_exclaim","title_question"
]

extract_features_udf = F.udf(extract_features, ArrayType(DoubleType()))
test_df = test_df.withColumn("features_array", extract_features_udf(F.col("title"), F.col("text")))

for i, fname in enumerate(feature_names):
    test_df = test_df.withColumn(fname, F.col("features_array")[i])

test_df = test_df.drop("features_array").na.fill(0, subset=feature_names)

print("✅ Added handcrafted features:", feature_names[:3], "...")

# ============================================================
# 5️⃣ CHẠY DỰ ĐOÁN BẰNG MÔ HÌNH
# ============================================================
print("🔮 Predicting probabilities...")
pred_df = model.transform(test_df)

# UDF lấy xác suất nhãn = 1 từ vector probability
get_prob = F.udf(lambda v: float(v[1]), DoubleType())
pred_df = pred_df.withColumn("probability_helpful", get_prob(F.col("probability")))

# Chỉ giữ 2 cột cần thiết
submission_df = pred_df.select(
    F.col("id").alias("review_id"),
    F.col("probability_helpful")
)

# ============================================================
# 6️⃣ LƯU KẾT QUẢ RA CSV
# ============================================================
output_path = "hdfs://namenode:9000/data/output/submission_spark.csv"
submission_df.coalesce(1).write.mode("overwrite").option("header", True).csv(output_path)

print(f"💾 Submission saved to HDFS at: {output_path}")
print("✅ DONE — Bạn có thể tải file từ thư mục /data/output trong HDFS UI.")

spark.stop()
print("🚀 Spark session stopped")
