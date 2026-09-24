import sys
from pyspark.sql import DataFrame, Window
from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.sql.functions import array, col, collect_list, explode, greatest, least, row_number
from pyspark.sql.types import StructType

from steps.utils import writeDF
from steps.init import baseData
from steps.task1 import uniqueEdges

# Part 2
allNodes = (baseData
            .select(
                explode(array("src","dst")).alias("src")
                )
            .persist()
            )
writeDF(allNodes,"allNodes")
uniqueNodes = allNodes.distinct()
writeDF(uniqueNodes,"uniqueNodes")
allNodes.unpersist()

inverseUniqueEdges = uniqueEdges.select(
        col("src").alias("dst"),
        col("dst").alias("src")
        )

# "src" = the node; "edges" = list of connected nodes
edgesByNode = (uniqueEdges
               .union(inverseUniqueEdges)
               .groupBy("src")
               .agg(collect_list("dst").alias("edges"))
               .withColumnRenamed("src","nodeID")
               .persist()
               )


def same_groups(prevDF: DataFrame | None, curDF: DataFrame):
    if prevDF is None:
        return False
    prevDFRenamed = prevDF.withColumnRenamed("groupID","previousGroupID")
    # Might be inefficient?
    diffRows = (curDF
                .join(prevDFRenamed, on="groupID", how="inner")
                .filter(col("groupID") != col("previousGroupID"))
                ).count()
    return diffRows == 0

def propogate_groups(df: DataFrame):
    byGroup = df.select(
            col("nodeID").alias("neighborID"),
            col("groupID").alias("neighborGroup")
            )

    lowestAdjacentGroup = (df
                           .withColumn("neighborID", explode("edges"))
                           .join(byGroup, on="neighborID", how="left")
                           .groupBy("nodeID")
                           .agg(F.min("neighborGroup").alias("lowestNeighborGroup"))
                           )

    return (df
            .join(lowestAdjacentGroup, on="nodeID", how="left")
            .select(
                col("nodeID"),
                col("edges"),
                F.least("groupID","lowestNeighborGroup").alias("groupID")
                )
            )


prevGroups = None
nodeWindow = Window().orderBy("src")
newGroups = (edgesByNode
                .withColumn("groupID", row_number().over(nodeWindow))
                .persist()
                )

while not same_groups(prevGroups, newGroups):
    if prevGroups is not None:
        prevGroups.unpersist()
    prevGroups = newGroups
    newGroups = propogate_groups(newGroups)












