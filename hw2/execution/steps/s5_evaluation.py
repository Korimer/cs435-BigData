

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

from ..utils.printing import remember

from . import s2_tf_idf_extraction, s3_train_baseline, s4_select_model

from . import s1_load_data

def evaluateOn(predictions, metric, label=None):
    ev = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName=metric
    )
    if label is not None:
        ev = ev.setMetricLabel(float(label))
    return ev.evaluate(predictions)

def run():
    bestParameters = s4_select_model.best
    full_training_set = s1_load_data.trainData.union(s1_load_data.validationData)

    classifier = (
            s3_train_baseline.getClassifier()
            .setNumTrees(bestParameters["numTrees"])
            .setMaxDepth(bestParameters["maxDepth"])
            .setMinInstancesPerNode(bestParameters["minInstancesPerNode"])
            )

    stages = s2_tf_idf_extraction.getPipelineStages()
    stages.append(classifier)

    final_model = Pipeline(stages=stages).fit(full_training_set)

    predictions = final_model.transform(s1_load_data.testData).cache()

    remember("5- accuracy", evaluateOn(predictions, "accuracy"))
    remember("5- weighted precision", evaluateOn(predictions, "weightedPrecision"))
    remember("5- weighted recall", evaluateOn(predictions, "weightedRecall"))
    remember("5- weighted F1", evaluateOn(predictions, "f1"))

    precision,recall,f1 = {},{},{}
    for textlabel, numlabel in s1_load_data.CATEGORIES_WITH_LABELS:
        precision[textlabel] = round(evaluateOn(predictions, "precisionByLabel",numlabel), 4)
        recall[textlabel]    = round(evaluateOn(predictions, "recallByLabel",numlabel),     4)
        f1[textlabel]        = round(evaluateOn(predictions, "fMeasureByLabel",numlabel),   4)
    remember("5- per-label precision", precision)
    remember("5- per-label recall", recall)
    remember("5- per-label f1", f1)

    remember("5- average f1", sum(f1.values()) / len(f1))
