# Part 2


import pyspark.sql.functions as F

from .utils import writeDF
from .init import baseData


allNodes = (baseData
            .select(
                F.explode(F.array("src","dst")).alias("src")
                )
            .persist()
            )
writeDF(allNodes,"allNodes")
uniqueNodes = allNodes.distinct()
writeDF(uniqueNodes,"uniqueNodes")
allNodes.unpersist()

