import time

from pyspark import RDD
from pyspark.ml import Pipeline
from pyspark.ml.feature import IDF, HashingTF, RegexTokenizer, StopWordsRemover
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

DATA = "/bbc"      # local mode: "file:///full/path/to/bbc"

spark = SparkSession.builder.appName("Lab4").getOrCreate()

# Reading in the DataFrame
raw = spark.read.text(f"{DATA}/*/*.txt", wholetext=True).withColumn("path", F.input_file_name())

labels = spark.createDataFrame(
    [("business", 0.0), ("entertainment", 1.0), ("politics", 2.0), ("sport", 3.0), ("tech", 4.0)],
    "category string, label double")

def demo_feature_stages():
    return [
        RegexTokenizer(inputCol="text", outputCol="words", pattern="[a-z]+", gaps=False, minTokenLength=3),
        StopWordsRemover(inputCol="words", outputCol="kept"),
        HashingTF(inputCol="kept", outputCol="counts", numFeatures=2048),
        IDF(inputCol="counts", outputCol="features"),
    ]

# Cleaning the DataFrame
docs = (raw
        .withColumn("category", F.regexp_extract("path", r"([^/]+)/([^/]+)$", 1))     # Using regex to select just the directory name from the path
        .withColumn("file_name", F.regexp_extract("path", r"([^/]+)/([^/]+)$", 2))    # Using regex to select just the file name from the path
        .withColumn("doc_id", F.concat_ws("/", "category", "file_name"))              # Concat With Separator, makes doc_id= category/file_name
        .withColumn("title", F.get(F.split("value", "\n", 2), 0))                     # Extracts the first line from the "value" column, leaves everything else
        .join(F.broadcast(labels), "category")                                        # Broadcasts our labels table to every worker, then matches each article's category with the corresponding value
        .select("doc_id", "category", "label", "title", F.col("value").alias("text")) # Declares which columns we want to keep, and what we want to call them
        .cache())
print("articles:", docs.count())

# q1

(docs.groupBy("category")
    .agg(F.count("*").alias("article_count"), F.countDistinct("text").alias("distinct_texts"))
    .withColumn("redundant", F.col("article_count") - F.col("distinct_texts"))
    .orderBy("category")
    .show())
# q2
clean = ( docs
         .groupBy("text")
        .agg(F.min("doc_id").alias("doc_id"))
        .cache()
        )
print("articles kept:", clean.count())

# q3
train_ids, test_ids = (
        clean.select("doc_id")
        .repartition(8, "doc_id")
        .randomSplit([.8,.2], seed=42)
        )
train = clean.join(train_ids, "doc_id").cache()
test = clean.join(test_ids, "doc_id").cache()
print("train:", train.count(), "| test:", test.count())
print("in both: ", train_ids.intersect(test_ids).count())
time.sleep(20)

stages = demo_feature_stages()
pipeline = Pipeline(stages=stages)
model = pipeline.fit(train)
print("fitted stages:", [type(stage).__name__ for stage in model.stages])
row = model.transform(clean.limit(1)).first()
print("article:", row["doc_id"])
print("tokens before stop-word removal:", len(row["words"]))
print("tokens after stop-word removal:", len(row["kept"]))
print("nonzero features:", row["features"].numNonzeros())
