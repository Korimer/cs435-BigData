from time import perf_counter
from typing import Any

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.param import Param
from pyspark.ml.tuning import ParamGridBuilder


from ..utils.printing import remember, rememberDf
from ..utils.timing import snap

from . import s2_tf_idf_extraction
from . import s3_train_baseline


allParamsTested: list[dict[str, Any]]

RESULT_COLUMNS = [
    "numTrees",
    "maxDepth",
    "minInstancesPerNode",
    "featureSubsetStrategy",
    "maxBins",
    "seed",
    "val_accuracy",
    "val_weighted_f1",
    "fit_time_sec",
]

def getForestParams(classifier: RandomForestClassifier) -> list[dict[Param[Any], Any]]:
    return (ParamGridBuilder()
            .addGrid(classifier.numTrees, [1, 5, 20, 50, 100])
            .addGrid(classifier.maxDepth, [5, 10, 25])
            .addGrid(classifier.minInstancesPerNode, [1, 5])
            ).build()

def run():
    global allParamsTested
    starttime = perf_counter()

    base_classifier = s3_train_baseline.getClassifier()
    grid = getForestParams(base_classifier)

    trainFeats = s2_tf_idf_extraction.trainFeatures
    validFeats = s2_tf_idf_extraction.validationFeatures

    # materialize the cached features so no fit pays for TF-IDF
    trainFeats.count()
    validFeats.count()

    allParamsTested = []
    for i, params in enumerate(grid):
        snap()
        model = base_classifier.fit(trainFeats, params)
        fit_time = snap()

        acc, f1 = s3_train_baseline.getAccAndF1(model.transform(validFeats))
        stats = {
            "numTrees": params[base_classifier.numTrees],
            "maxDepth": params[base_classifier.maxDepth],
            "minInstancesPerNode": params[base_classifier.minInstancesPerNode],
            "featureSubsetStrategy": base_classifier.getFeatureSubsetStrategy(),
            "maxBins": base_classifier.getMaxBins(),
            "seed": base_classifier.getSeed(),
            "val_accuracy": float(acc),
            "val_weighted_f1": float(f1),
            "fit_time_sec": round(fit_time, 2),
        }
        allParamsTested.append(stats)
        remember(f"4a- grid entry {i} - val_accuracy", stats["val_accuracy"])
        remember(f"4a- grid entry {i} - val_weighted_f1", stats["val_weighted_f1"])
        remember(f"4a- grid entry {i} - fit_time_sec", stats["fit_time_sec"])

    remember("4a- time transpired", perf_counter() - starttime)

    results_df = trainFeats.sparkSession.createDataFrame(
        [tuple(s[c] for c in RESULT_COLUMNS) for s in allParamsTested],
        RESULT_COLUMNS,
    )
    rememberDf("4a- complete results table", results_df)
