from pyspark.sql import DataFrame


import pyspark.sql.functions as F

from . import s1_task1
from .utils import mostRecentChk, writeChk, writeDF, writeInt

allEdges: DataFrame

def run():
    uniqueEdges = s1_task1.uniqueEdges
    global allEdges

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

    writeInt(allEdges.count(),"allEdgesCount")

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
                             .join(byGroup, on="neighborID", how="inner")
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

    groupCheckpoint = "groupPropogationGeneration"
    checkpoint = mostRecentCheckpoint(groupCheckpoint)

    initial_loopcount, curGroups = checkpoint
    
    if curGroups is None:
        curGroups = allEdges.withColumn("groupID",F.col("nodeID")).localCheckpoint(eager=True)
        loopcount = 0
    else:
        loopcount = initial_loopcount
    
    prevGroups = propogate_groups(curGroups)

    writeInt(curGroups.count(), "initialCurGroupCount")

    while not same_groups(prevGroups, curGroups):
        prevGroups = curGroups
        curGroups = propogate_groups(curGroups).localCheckpoint(eager=True)
        loopcount += 1

    if loopcount != initial_loopcount:
        writeCheckpoint(curGroups,groupCheckpoint,loopcount)

    groupedNodes = curGroups

    writeDF(groupedNodes, "finalGroupList")

    groupCount = groupedNodes.select("groupID").distinct().count()

    writeInt(groupCount, "numberOfGroups")

    idOfLargestGroup = (
            groupedNodes
            .groupBy("groupID")
            .count()
            .orderBy(F.desc("count"))
            .drop("count")
            .limit(1)
            ).collect()[0]["groupID"]

    # inner join means you drop every column different from the group id
    largestGroupEdges = groupedNodes.filter(F.col("groupID") == F.lit(idOfLargestGroup))
    # Divide by 2 since i made edges bi-directional
    numEdgesInLargestGroup = largestGroupEdges.count() // 2
    numNodesInLargestGroup = largestGroupEdges.select("nodeID").distinct().count()

    writeInt(idOfLargestGroup,"idOfLargestGroup")
    writeInt(numEdgesInLargestGroup,"numEdgesOfLargestGroup")
    writeInt(numNodesInLargestGroup,"numNodesOfLargestGroup")
    largestGroupEdges.unpersist()
