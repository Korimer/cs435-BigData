from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql import DataFrame
import pyspark.sql.functions as F

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier

from ..utils.printing import remember, rememberDf
from ..utils.timing import snap

from . import s1_load_data
from . import s2_tf_idf_extraction

def getClassifier():
    return RandomForestClassifier(
            labelCol="label",
            featuresCol="features",
            numTrees=20,
            maxDepth=5,
            featureSubsetStrategy="sqrt",
            minInstancesPerNode=1,
            maxBins=32,
            seed=42,
            )

def getMajorityClass() -> float:
    return (
            s1_load_data.trainData
            .groupBy("label")
            .count()
            .orderBy(F.desc("count"))
            .first()
            )["label"] # pyright: ignore[reportOptionalSubscript]


def getMajorityClassStr(majoritylabel: float) -> str:
    return [
            textlabel
            for textlabel, numlabel in s1_load_data.CATEGORIES_WITH_LABELS
            if numlabel == majoritylabel
            ][0]

def getAccAndF1(dfWithPrediction: DataFrame):
    acc = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="accuracy"
    ).evaluate(dfWithPrediction)
    f1 = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    ).evaluate(dfWithPrediction)
    return acc, f1

def run():
    snap()
    # Majority prediction
    majority_class = getMajorityClass()
    majority_train_time = snap()

    majority_predictions = (
            s1_load_data.validationData
            .withColumn("prediction", F.lit(float(majority_class)))
            ).cache()

    remember("3- majority class label", getMajorityClassStr(majority_class))
    rememberDf("3- majority predictions", majority_predictions.select("doc_id","prediction"))
    majority_acc, majority_f1 = getAccAndF1(majority_predictions)
    remember("3- majority prediction accuracy", majority_acc)
    remember("3- majority prediction f1", majority_f1)
    
    majority_predictions.unpersist()
    remember("3- time transpired by part 3 majority class", snap())

    # Random Forest
    all_stages = s2_tf_idf_extraction.getPipelineStages()
    all_stages.append(getClassifier())
    pipeline = Pipeline(stages=all_stages)

    snap()
    default_forest_model = pipeline.fit(s1_load_data.trainData)
    forest_train_time = snap()
    remember("3- random forest training time", forest_train_time)

    forest_predictions = default_forest_model.transform(s1_load_data.validationData).cache()

    rememberDf("3- random forest predictions", forest_predictions.select("doc_id","rawPrediction","prediction"))
    forest_acc, forest_f1 = getAccAndF1(forest_predictions)
    remember("3- random forest prediction accuracy", forest_acc)
    remember("3- random forest prediction f1", forest_f1)

    forest_predictions.unpersist()
    remember("3- time transpired by part 3 random forest", snap())

    remember("3- results table", [
        {
            "model": "Majority class",
            "accuracy": majority_acc,
            "weighted_f1": majority_f1,
            "train_time_s": majority_train_time,  # or None
        },
        {
            "model": "Random Forest (20 trees, depth 5)",
            "accuracy": forest_acc,
            "weighted_f1": forest_f1,
            "train_time_s": forest_train_time,
        },
    ])
