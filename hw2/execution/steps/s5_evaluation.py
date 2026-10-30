import pyspark.sql.functions as F
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

from ..utils.printing import remember, rememberDf

from . import s1_load_data, s2_tf_idf_extraction, s3_train_baseline, s4_select_model


def evaluateOn(predictions, metric):
    return MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName=metric
    ).evaluate(predictions)


def run():
    best = s4_select_model.best
    full_train = s1_load_data.trainData.unionByName(s1_load_data.validationData)

    classifier = (
        s3_train_baseline.getClassifier()
        .setNumTrees(best["numTrees"])
        .setMaxDepth(best["maxDepth"])
        .setMinInstancesPerNode(best["minInstancesPerNode"])
    )
    stages = s2_tf_idf_extraction.getPipelineStages() + [classifier]

    model = Pipeline(stages=stages).fit(full_train)
    predictions = model.transform(s1_load_data.testData).cache()

    remember("5- accuracy", evaluateOn(predictions, "accuracy"))
    remember("5- weighted precision", evaluateOn(predictions, "weightedPrecision"))
    remember("5- weighted recall", evaluateOn(predictions, "weightedRecall"))
    remember("5- weighted F1", evaluateOn(predictions, "f1"))

    names = s1_load_data.ALL_CATEGORIES
    label_df = predictions.sparkSession.createDataFrame(
        s1_load_data.CATEGORIES_WITH_LABELS, ["category", "label"]
    )

    # one row per (true label, predicted label) with its count
    pairs = predictions.groupBy("label", "prediction").count().cache()

    cm = (
        pairs.groupBy("label")
        .pivot("prediction", [float(i) for i in range(len(names))])
        .sum("count")
        .na.fill(0)
        .join(label_df, "label")
        .orderBy("label")
        .select(
            F.col("category").alias("true \\ predicted"),
            *[F.col(f"`{float(i)}`").alias(n) for i, n in enumerate(names)],
        )
    )
    rememberDf("5- confusion matrix", cm)

    tp = pairs.filter("label = prediction").select("label", F.col("count").alias("tp"))
    support = pairs.groupBy("label").agg(F.sum("count").alias("support"))
    predicted = pairs.groupBy(F.col("prediction").alias("label")).agg(F.sum("count").alias("predicted"))

    p, r = F.col("precision"), F.col("recall")
    per_class = (
        label_df.join(tp, "label", "left")
        .join(support, "label", "left")
        .join(predicted, "label", "left")
        .na.fill(0)
        .withColumn("precision", F.when(F.col("predicted") > 0, F.col("tp") / F.col("predicted")).otherwise(0.0))
        .withColumn("recall", F.when(F.col("support") > 0, F.col("tp") / F.col("support")).otherwise(0.0))
        .withColumn("f1", F.when(p + r > 0, 2 * p * r / (p + r)).otherwise(0.0))
        .orderBy("label")
    )
    rememberDf("5- per-class metrics", per_class.select("category", "support", "precision", "recall", "f1"))
    remember("5- macro F1", per_class.agg(F.avg("f1")).first()[0])

    remember("5- confusion matrix (rows=true, cols=predicted)", [r.asDict() for r in cm.collect()])
    remember("5- per-class metrics", [r.asDict() for r in per_class.select("category", "support", "precision", "recall", "f1").collect()])
    remember("5- selected config", best)
    remember("5- val_weighted_f1 vs test weighted_f1", f"{best['val_weighted_f1']:.4f} / {evaluateOn(predictions, 'f1'):.4f}")
    remember("5- full training set size", full_train.count())

    pairs.unpersist()
    predictions.unpersist()
