from pyspark.sql import DataFrame
import pyspark.sql.functions as F

from .utils import writeDF
from .setup import baseData

uniqueNodes: DataFrame

def run():
    global uniqueNodes
    allNodes = (baseData
                .select(
                    F.explode(F.array("src","dst")).alias("src")
                    )
                .persist()
                )
    writeDF(allNodes,"allNodes")
    baseData.unpersist()
    uniqueNodes = allNodes.distinct()
    writeDF(uniqueNodes,"uniqueNodes")
    allNodes.unpersist()
