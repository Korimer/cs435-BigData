# Part 2
from pyspark.sql import DataFrame, Window


import pyspark.sql.functions as F

from .task1 import uniqueEdges
from .utils import writeDF

inverseUniqueEdges = uniqueEdges.select(
        F.col("dst").alias("src"),
        F.col("src").alias("dst")
        )

# "nodeID" = the node; "edges" = list of connected nodes
allEdges = (uniqueEdges
            .union(inverseUniqueEdges)
            .select(
                F.col("src").alias("nodeID"),
                F.col("dst").alias("neighborID")
            )
            .persist()
            )

def same_groups(prevDF: DataFrame | None, curDF: DataFrame):
    if prevDF is None:
        return False
    prevGroup = prevDF.select("nodeID", "groupID")
    curGroup = curDF.select("nodeID", "groupID")
    diffRows = curGroup.exceptAll(prevGroup).limit(1).count()
    return diffRows == 0

def propogate_groups(df: DataFrame):
    byGroup = df.drop("neighborID").select(
            F.col("nodeID").alias("neighborID"),
            F.col("groupID").alias("neighborGroup")
            )

    allNeighborGroups = (df
                         .join(byGroup, on="neighborID", how="left")
                         .groupBy("nodeID", "groupID")
                         .agg(
                             F.min("neighborGroup").alias("smallestNeighbor")
                             )
                         .select(
                             F.col("nodeID"),
                             F.least("groupID","smallestNeighbor").alias("groupID")
                             )
                         )

    return (df
            .drop("groupID") # drop so it can be replaced
            .join(allNeighborGroups, on="nodeID", how="left")
            .select(
                F.col("nodeID"),
                F.col("neighborID"),
                F.col("groupID"),
                )
            )


prevGroups = None
# groupID starts as the same thing as node id
curGroups = allEdges.withColumn("groupID",F.col("nodeID")).localCheckpoint(eager=True)

loopcount = 0

while not same_groups(prevGroups, curGroups):
    newGroups = propogate_groups(curGroups).localCheckpoint(eager=True)

    loopcount += 1

    if prevGroups is not None:
        prevGroups.unpersist()

    prevGroups = curGroups
    curGroups = newGroups

groupedNodes = curGroups

writeDF(groupedNodes.drop("neighborID").distinct(), "groupedNodes")

raise Exception("loopcount is " + str(loopcount))
