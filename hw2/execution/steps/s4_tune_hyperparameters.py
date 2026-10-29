from time import time
from typing import Any

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.param import Param
from pyspark.ml.tuning import ParamGridBuilder

from ..utils.timing import snap
from ..utils.printing import remember

from . import s2_tf_idf_extraction
from . import s3_train_baseline

allParamsTested: list[dict[str,Any]]

def getForestParams(classifier: RandomForestClassifier) -> list[dict[Param[Any], Any]]:
    return (ParamGridBuilder()
            .addGrid(classifier.numTrees, [1,5,20,50,100])
            .addGrid(classifier.maxDepth, [5,10,25])
            .addGrid(classifier.minInstancesPerNode, [1,5])
            ).build()

def run():
    starttime = time()
    
    base_classifier = s3_train_baseline.getClassifier()
    grid = getForestParams(base_classifier)

    trainFeats = s2_tf_idf_extraction.trainFeatures
    validFeats = s2_tf_idf_extraction.validationFeatures

    global allParamsTested
    allParamsTested = []

    for i in range(len(grid)):
        params = grid[i]
        alt_forest = base_classifier.fit(trainFeats, params)
        fit_time = snap()

        alt_forest_predictions = alt_forest.transform(validFeats)
        acc, f1 = s3_train_baseline.getAccAndF1(alt_forest_predictions)
        stats = {
                "numTrees": params[base_classifier.numTrees],
                "maxDepth": params[base_classifier.maxDepth],
                "minInstancesPerNode": params[base_classifier.minInstancesPerNode],
                "val_accuracy": float(acc),
                "val_weighted_f1": float(f1),
                "fit_time_sec": fit_time,
                }
        allParamsTested.append(stats)
        remember(f"4a- grid entry {i} - val_accuracy", stats["val_accuracy"])
        remember(f"4a- grid entry {i} - val_weighted_f1", stats["val_weighted_f1"])
    remember("4a- time transpired", time() - starttime)
