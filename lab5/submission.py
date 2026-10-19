# pyright: basic
import time
from typing import List, Union

from pyspark.ml import Estimator, Pipeline, Transformer
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import IDF, HashingTF, RegexTokenizer, StopWordsRemover
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


PipelineStage = Union[Estimator, Transformer]

DATA = "/Lab4/bbc"      # local mode: "file:///full/path/to/bbc"
CATEGORIES = ["business", "entertainment", "politics", "sport", "tech"]

spark = SparkSession.builder.appName("Lab5").getOrCreate()

labels = spark.createDataFrame(
    [(category, float(i)) for i, category in enumerate(CATEGORIES)],
    "category string, label double")

def feature_stages() -> List["PipelineStage"]:
    return [
        RegexTokenizer(inputCol="text", outputCol="words", pattern="[a-z]+", gaps=False, minTokenLength=3),
        StopWordsRemover(inputCol="words", outputCol="kept"),
        HashingTF(inputCol="kept", outputCol="counts", numFeatures=2048),
        IDF(inputCol="counts", outputCol="features"),
    ]

# %%

'''
Where Lab 4 left off:
We read the archive into a DataFrame and removed the 98 duplicate articles, leaving one row per article.
--------------------------------------------
| doc_id | category | label | title | text |
--------------------------------------------
'''

# Reading in the DataFrame
raw = spark.read.text(f"{DATA}/*/*.txt", wholetext=True).withColumn("path", F.input_file_name())

# Cleaning the DataFrame
docs = (raw
        .withColumn("category", F.regexp_extract("path", r"([^/]+)/([^/]+)$", 1))
        .withColumn("file_name", F.regexp_extract("path", r"([^/]+)/([^/]+)$", 2))
        .withColumn("doc_id", F.concat_ws("/", "category", "file_name"))
        .withColumn("title", F.get(F.split("value", "\n", 2), 0))
        .join(F.broadcast(labels), "category")
        .select("doc_id", "category", "label", "title", F.col("value").alias("text")))


# Removing the duplicates
clean = (docs.groupBy("category", "label", "title", "text")
             .agg(F.min("doc_id").alias("doc_id"))
             .cache())

# %%

print("articles:", clean.count())

# %%

# Turns a DataFrame of doc_ids back into full rows, laid out the same way on every machine
def rows_for(ids):
    return clean.join(ids, "doc_id").repartition(8, "doc_id").sortWithinPartitions("doc_id").cache()

# evaluate(predictions) on either of these returns one number
accuracy = MulticlassClassificationEvaluator(metricName="accuracy")
weighted_f1 = MulticlassClassificationEvaluator(metricName="f1")

# %%


'''
Question 1: Three sets

Last time, we split the articles into train and test sets. We now need a third set, validation, to compare
models on, so that the test set can stay untouched until the very end.
What function would we call on ids to split it into our three required sets?
The first overlap check is written for you. How do we check the other pair that involves test?
'''
ids = clean.select("doc_id").repartition(8, "doc_id")
train_ids, validation_ids, test_ids = ids.randomSplit([.6, .2, .2] , seed = 42)

# %%

# Check that each of our sets contain no overlap
train, validation, test = rows_for(train_ids), rows_for(validation_ids), rows_for(test_ids)
print("train:", train.count(), "| validation:", validation.count(), "| test:", test.count())
print("train/validation overlap:", train.select("doc_id").intersect(validation.select("doc_id")).count())
print("train/test overlap:", train.select("doc_id").intersect(test.select("doc_id")).count())
print("validation/test overlap:", validation.select("doc_id").intersect(test.select("doc_id")).count())

# %%

'''
Question 2: A baseline and a first model

A model is only good if it beats guessing. Our baseline guesses the most common category every time.
Which of our three sets should the baseline learn the most common category from?
Our pipeline needs the feature stages followed by the forest. How do we build that list?
Which set do we fit on, and which set do we score on?
'''
majority = train.groupBy("label").count().orderBy(F.desc("count"), "label").first()["label"]
baseline = validation.withColumn("prediction", F.lit(majority))
print("majority category:", CATEGORIES[int(majority)], "| baseline accuracy:", round(accuracy.evaluate(baseline), 4))

forest = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=10, maxDepth=4, seed=42)
pipeline = Pipeline(stages=feature_stages() + [forest])

# Create our PipelineModel
model = pipeline.fit(train)

predictions = model.transform(validation).select("label", "prediction").cache()
print("forest accuracy:", round(accuracy.evaluate(predictions), 4),
      "| weighted F1:", round(weighted_f1.evaluate(predictions), 4))

# %%

'''
Question 3: Tuning

We want to try four forests and keep the best one.
Which set should the feature stages be fitted on?
Inside the loop, which DataFrame do we fit each forest on, and which do we score it on?
min() keeps the smallest key, so what should the key be?
'''
grid = (ParamGridBuilder()
        .addGrid(forest.numTrees, [10, 40])
        .addGrid(forest.maxDepth, [4, 8])
        .build())

feature_model = Pipeline(stages=feature_stages()).fit(train)
train_features = feature_model.transform(clean).select("label", "features").cache()
validation_features = feature_model.transform(validation).select("label", "features").cache()
print("cached rows:", train_features.count(), validation_features.count())

results = []
for params in grid:
    start_time = time.time()
    fitted = forest.fit(train_features, params)
    fit_seconds = time.time() - start_time

    scored = fitted.transform(validation_features).select("label", "prediction").cache()
    results.append({
        "numTrees": params[forest.numTrees],
        "maxDepth": params[forest.maxDepth],
        "accuracy": accuracy.evaluate(scored),
        "weighted_f1": weighted_f1.evaluate(scored),
        "fit_seconds": fit_seconds,
    })

for r in sorted(results, key=lambda r: (r["numTrees"], r["maxDepth"])):
    print("numTrees %3d  maxDepth %d  accuracy %.4f  weighted F1 %.4f  fit %.1fs"
          % (r["numTrees"], r["maxDepth"], r["accuracy"], r["weighted_f1"], r["fit_seconds"]))

best = min(results, key=lambda r: '''[YOUR CODE HERE]''')
print("selected: numTrees", best["numTrees"], "maxDepth", best["maxDepth"])

train_features = train
val_features = validation
'''
Question 4: The final model

The validation set has done its job. We now train one last time on every article that is not
in the test set, then use the test set exactly once. How do we combine the two DataFrames?
The confusion matrix has one row per true category. What do we group by?
Recall for a category is the share of its articles that we predicted correctly. How do we
compute it from the two columns we just aggregated?
'''
final_forest = RandomForestClassifier(labelCol="label", featuresCol="features",
                                      numTrees=best["numTrees"], maxDepth=best["maxDepth"], seed=42)
final_model = Pipeline(stages=feature_stages() + [final_forest]).fit(train_features.union(val_features))

test_predictions = (final_model.transform(test)
                    .select("doc_id", "category", "label", "prediction")
                    .cache())
print("test accuracy:", round(accuracy.evaluate(test_predictions), 4),
      "| weighted F1:", round(weighted_f1.evaluate(test_predictions), 4))


# Gives each numeric prediction its category name
names = spark.createDataFrame(
    [(float(i), category) for i, category in enumerate(CATEGORIES)],
    "prediction double, predicted string")

(test_predictions.join(names, "prediction")
                 .groupBy("category").pivot("predicted", CATEGORIES).count().fillna(0)
                 .orderBy("category")
                 .show())

(test_predictions.groupBy("category")
                 .agg(F.count("*").alias("articles"),
                      F.sum((F.col("label") == F.col("prediction")).cast("int")).alias("correct"))
                 .withColumn("recall", F.round(F.col("correct") / F.col("articles"), 4))
                 .orderBy("category")
                 .show())

spark.stop()
