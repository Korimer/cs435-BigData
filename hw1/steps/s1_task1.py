from pyspark.sql import DataFrame
from pyspark.sql.functions import col
import pyspark.sql.functions as F

from . import setup
from .utils import writeDF, writeInt

uniqueEdges: DataFrame

def run():
    baseData = setup.baseData
    writeDF(baseData, "baseData")

    noSelfLoops = baseData.filter(col("src") != col("dst")).persist()
    writeDF(noSelfLoops, "noSelfLoops")

    global uniqueEdges

    uniqueEdges = (noSelfLoops
                   .select(
                       F.least("src","dst").alias("src"),
                       F.greatest("src","dst").alias("dst"),
                       )
                   .distinct()
                   .persist())
    writeDF(uniqueEdges, "uniqueEdges")
    writeInt(uniqueEdges.count(), "edgeCount")
    noSelfLoops.unpersist()
