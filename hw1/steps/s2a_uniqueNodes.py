from pyspark.sql import DataFrame
import pyspark.sql.functions as F

from .utils import writeDF, writeInt
from . import setup

uniqueNodes: DataFrame

def run():
    baseData = setup.baseData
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
    writeInt(uniqueNodes.count(),"nodeCount")
    allNodes.unpersist()
