from typing import Any

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.param import Param
from pyspark.ml.tuning import ParamGridBuilder

from ..utils.timing import snap
from ..utils.printing import remember

from . import s4_tune_hyperparameters

def run():
    global best
    test_results = s4_tune_hyperparameters.allParamsTested
    # ... tuning loop fills `results` ...

    best = test_results[0]
    for r in test_results[1:]:
        a = (round(r["val_weighted_f1"], 4), -r["maxDepth"], -r["numTrees"], r["minInstancesPerNode"])
        b = (round(best["val_weighted_f1"], 4), -best["maxDepth"], -best["numTrees"], best["minInstancesPerNode"])
        if a > b:
            best = r

    remember("4b- best numTrees", best["numTrees"])
    remember("4b- best maxDepth", best["maxDepth"])
    remember("4b- best minInstancesPerNode", best["minInstancesPerNode"])
    remember("4b- best val_weighted_f1", best["val_weighted_f1"])

