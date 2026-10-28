from typing import Any

from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.param import Param
from pyspark.ml.tuning import ParamGridBuilder

from ..utils.timing import snap
from ..utils.printing import remember

def getForestParams(rfclassifier: RandomForestClassifier) -> list[dict[Param[Any], Any]]:
    return (ParamGridBuilder()
            .addGrid(rfclassifier.numTrees, [1, 5, 20, 50, 100])
            .addGrid(rfclassifier.maxDepth, [5, 10, 25])
            .addGrid(rfclassifier.minInstancesPerNode, [1, 5])
            ).build() # pyright: ignore
def run():

    remember("time transpired by part3:", snap())
    rfclassifier = RandomForestClassifier(
            featureSubsetStrategy="sqrt",
            maxBins=32,
            seed=42
            )
    paramGrid = getForestParams(rfclassifier)

    results = []
    for paramset in paramGrid:
        cur_rfclassifier = rfclassifier.copy(paramset)
    remember("time transpired by part4b:", snap())
