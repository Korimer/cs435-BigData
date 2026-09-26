
from . import s2bc_graphGrouping

import pyspark.sql.functions as F

from .utils import writeDF, writeInt

def run():
    allEdges = s2bc_graphGrouping.allEdges
    vertexAliased = allEdges.withColumnRenamed("nodeID","vertex")
    edge1 = vertexAliased.withColumnRenamed("neighborID","edge1")
    edge2 = vertexAliased.withColumnRenamed("neighborID","edge2")
    allPotentialTriangles = (
            edge1
            .join(
                other=edge2,
                on="vertex",
                how="left"
                )
            .filter(F.col("edge1") != F.col("edge2"))
            .filter(F.col("edge1") < F.col("edge2"))
            .distinct()
            )
    writeInt(allPotentialTriangles.count(),"potentialTriangleCount")

    existingEdges = allEdges.select(
            F.col("nodeID").alias("edge1"),
            F.col("neighborID").alias("edge2")
            )
    # Should be a list of vertex, edge1, edge2
    existingTriangles = (
            allPotentialTriangles
            .join(
                other=existingEdges,
                on=["edge1","edge2"],
                how="inner"
                )
            )
    triangleCount = (
            existingTriangles
            .groupBy("vertex")
            .count()
            .withColumnRenamed("count","triangleCount")
            .persist()
            )
    edgeCount = (
            allEdges
            .groupBy("nodeID")
            .count()
            .select(
                F.col("nodeID").alias("vertex"),
                (
                    (F.col("count") * (F.col("count") - F.lit(1)))
                    / F.lit(2)
                    )
                .alias("connectedTripleCount")
                )
            .persist()
            )
    clustering = (
            edgeCount
            .join(other=triangleCount,on="vertex",how="left")
            .select(
                F.col("vertex").alias("nodeID"),
                (F.col("triangleCount") / F.col("connectedTripleCount")).alias("clusteringCoefficient")
                )
            .persist()
            )
    writeDF(clustering,"clusteringCoefficientByNode")
    avgClustering = clustering.agg(F.avg("clusteringCoefficient").alias("avg"))
    writeDF(avgClustering,"averageClusteringCoefficient")
    clustering.unpersist()

    tripleTriangleCount = (
            triangleCount
            .agg((F.sum("triangleCount")).alias("closedTriples"))
            .persist()
            )
    totalTriangleCount = tripleTriangleCount.select((F.col("closedTriples") / F.lit(3)).alias("totalTriangleCount"))

    writeDF(totalTriangleCount,"totalTriangleCount")

    totalEdgeCount = (
            edgeCount
            .agg(F.sum("connectedTripleCount").alias("totalTripleCount"))
            )
    writeDF(totalEdgeCount, "connectedTripleCount")
    fractionOfTrianglesClosed = (
            tripleTriangleCount
            .crossJoin(totalEdgeCount)
            .select(
                (
                    F.col("closedTriples") / F.col("totalTripleCount")
                    )
                .alias("fractionOfClosedTriples")
                )
            )

    writeDF(fractionOfTrianglesClosed, "fractionOfClosedTriples")


    degrees = allEdges.groupBy("nodeID").count()

    degrees.agg(
        F.count("*").alias("numNodes"),
        F.sum("count").alias("degreeSum"),
        F.avg("count").alias("avgDegree"),
        F.min("count").alias("minDegree"),
        F.max("count").alias("maxDegree")
    ).show()



