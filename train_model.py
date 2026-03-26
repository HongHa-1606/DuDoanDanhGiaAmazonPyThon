import re, time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, DoubleType
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

# ------------------------
# 1️⃣ Khởi tạo Spark Session
# ------------------------
spark = SparkSession.builder.appName("Sentiment Analysis Training").getOrCreate()
print("🚀 Spark started")

# ------------------------
# 2️⃣ Load dữ liệu từ HDFS
# ------------------------
df = spark.read.json("hdfs://namenode:9000/data/output/cleaned_reviews/*.json")

# ------------------------
# 2a. Lọc review đã mua hàng
# ------------------------
df = df.filter(F.col("verified_purchase") == True)

# ------------------------
# 2b. Tạo label từ helpful_vote > 1
# ------------------------
df = df.withColumn("label", F.when(F.col("helpful_vote") > 1, 1).otherwise(0))

# ------------------------
# 2c. Truncate text để chống tràn RAM
# ------------------------
def truncate_text(s):
    if s:
        words = s.split()
        return " ".join(words[:500])
    return ""
truncate_udf = F.udf(truncate_text, StringType())
df = df.withColumn("text", truncate_udf(F.col("text")))

# ------------------------
# 2d. Feature extraction thủ công từ title + text
# ------------------------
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

extract_features_udf = F.udf(extract_features, F.ArrayType(DoubleType()))
df = df.withColumn("features_array", extract_features_udf(F.col("title"), F.col("text")))
for i, fname in enumerate(feature_names):
    df = df.withColumn(fname, F.col("features_array")[i])
df = df.drop("features_array")

# ------------------------
# 2e. Xử lý null trong các cột numeric
# ------------------------
df = df.na.fill(0, subset=feature_names)

# ------------------------
# 3️⃣ Chia train/validation/test
# ------------------------
train_df, val_df, test_df = df.randomSplit([0.7,0.15,0.15], seed=42)
train_df.cache(); val_df.cache(); test_df.cache()

# ------------------------
# 3a. Cân bằng class và tạo weightCol
# ------------------------
pos_count = train_df.filter(F.col("label")==1).count()
neg_count = train_df.filter(F.col("label")==0).count()
ratio = pos_count/neg_count if neg_count>0 else 1.0

train_df = train_df.withColumn(
    "weight",
    F.when(F.col("label")==1, ratio*1.2).otherwise(1.0)  # nhân 1.2 cho class 1
)

# ------------------------
# 4️⃣ Pipeline TF-IDF + LogisticRegression
# ------------------------
tokenizer = Tokenizer(inputCol="text", outputCol="words")
stopwords = StopWordsRemover(inputCol="words", outputCol="filtered")
tf = HashingTF(inputCol="filtered", outputCol="tf", numFeatures=5000)
idf = IDF(inputCol="tf", outputCol="tfidf_features")

# Kết hợp TF-IDF + các feature thủ công
assembler = VectorAssembler(
    inputCols=["tfidf_features"] + feature_names,
    outputCol="features",
    handleInvalid="keep"  # tránh lỗi null
)

lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight", maxIter=20)

pipeline = Pipeline(stages=[tokenizer, stopwords, tf, idf, assembler, lr])

# ------------------------
# 5️⃣ Train model
# ------------------------
model = pipeline.fit(train_df)
print("✅ Training completed")

# ------------------------
# 6️⃣ Hàm evaluate
# ------------------------
def evaluate_model(pred_df, dataset_name):
    evaluator_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
    evaluator_f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
    evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    
    auc = evaluator_auc.evaluate(pred_df)
    f1 = evaluator_f1.evaluate(pred_df)
    acc = evaluator_acc.evaluate(pred_df)
    
    print(f"\n📊 ---- {dataset_name} RESULTS ----")
    print(f"AUC-PR  : {auc:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("----------------------------------")

# ------------------------
# 7️⃣ Predict & evaluate
# ------------------------
evaluate_model(model.transform(train_df), "TRAINING")
evaluate_model(model.transform(val_df), "VALIDATION")
evaluate_model(model.transform(test_df), "TEST")

# ------------------------
# 8️⃣ Lưu model vào HDFS
# ------------------------
model_path = "hdfs://namenode:9000/data/models/sentiment_model"
model.write().overwrite().save(model_path)
print(f"\n Model saved to HDFS at: {model_path}")

# ------------------------
# 9️⃣ Giải phóng bộ nhớ
# ------------------------
train_df.unpersist(); val_df.unpersist(); test_df.unpersist()
spark.stop()
print("✅ Spark session stopped")
