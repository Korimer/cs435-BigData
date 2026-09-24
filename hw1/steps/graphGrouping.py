# Part 2
from pyspark.sql import DataFrame, Window


import pyspark.sql.functions as F

from .task1 import uniqueEdges
from .utils import writeDF

inverseUniqueEdges = (uniqueEdges
                      .withColumnRenamed("src","srcNOT")
                      .withColumnRenamed("dst","dstNOT")
                      .withColumnRenamed("dstNOT","src")
                      .withColumnRenamed("srcNOT","dst")
                      )

# "nodeID" = the node; "edges" = list of connected nodes
edgesByNode = (uniqueEdges
               .union(inverseUniqueEdges)
               .groupBy("src")
               .agg(F.collect_list("dst").alias("edges"))
               .withColumnRenamed("src","nodeID")
               .persist()
               )

def same_groups(prevDF: DataFrame | None, curDF: DataFrame):
    if prevDF is None:
        return False
    prevDFRenamed = prevDF.withColumnRenamed("groupID","previousGroupID")
    # Might be inefficient?
    diffRows = (curDF
                .join(prevDFRenamed, on="nodeID", how="inner")
                .filter(F.col("groupID") != F.col("previousGroupID"))
                .limit(1)
                ).count()
    return diffRows == 0

def propogate_groups(df: DataFrame):
    byGroup = df.select(
            F.col("nodeID").alias("neighborID"),
            F.col("groupID").alias("neighborGroup")
            )

    allNeighborGroups = (df
                         .withColumn("neighborID", F.explode("edges"))
                         .join(byGroup, on="neighborID", how="left")
                         .groupBy("nodeID", "groupID")
                         .agg(
                             F.min("groupID").alias("myGroup"), #groupID is an int so technically this does nothing
                             F.min("neighborGroup").alias("smallestNeighbor")
                             )
                         .select(
                             F.col("nodeID"),
                             F.least("myGroup","smallestNeighbor").alias("groupID")
                             )
                         )

    return (df
            .drop("groupID") # drop so it can be replaced
            .join(allNeighborGroups, on="nodeID", how="left")
            .select(
                F.col("nodeID"),
                F.col("edges"),
                F.col("groupID"),
                )
            )


prevGroups = None
nodeWindow = Window().orderBy("nodeID")
curGroups = (
        edgesByNode
        .withColumn("groupID", F.row_number().over(nodeWindow))
        .persist()
        )

loopcount = 0

while True:
    newGroups = propogate_groups(curGroups).persist()

    loopcount += 1

    if same_groups(curGroups, newGroups):
        newGroups.unpersist()
        break

    curGroups.unpersist()
    curGroups = newGroups

groupedNodes = curGroups

writeDF(groupedNodes.drop("edges"), "groupedNodes")


raise Exception("loopcount is " + str(loopcount))
