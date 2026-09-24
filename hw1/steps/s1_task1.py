from pyspark.sql import DataFrame
from pyspark.sql.functions import col
import pyspark.sql.functions as F

from .setup import baseData
from .utils import writeDF

uniqueEdges: DataFrame

def run():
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
    noSelfLoops.unpersist()
