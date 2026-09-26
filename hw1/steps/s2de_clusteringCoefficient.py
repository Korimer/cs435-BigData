from . import s2bc_graphGrouping
from .utils import writeRDD, writeInt
def run():
    allEdges = s2bc_graphGrouping.allEdges
    neighbors = allEdges.map(
        lambda x: (x[0], x[1])
    )
    edge1 = neighbors.map(
        lambda x: (x[0], x[1])
    )
    edge2 = neighbors.map(
        lambda x: (x[0], x[1])
    )
    allPotentialTriangles = (
        edge1
        .join(edge2)
        .map(lambda x: (
            x[0],
            x[1][0],
            x[1][1]
        ))
        .filter(lambda x: x[1] != x[2])
        .filter(lambda x: x[1] < x[2])
        .distinct()
    )
    writeInt(
        allPotentialTriangles.count(),
        "potentialTriangleCount"
    )
    existingEdges = allEdges.map(
        lambda x: (x[0], x[1])
    )
    potentialByEdge = allPotentialTriangles.map(
        lambda x: ((x[1], x[2]), x[0])
    )
    edgesByPair = existingEdges.map(
        lambda x: ((x[0], x[1]), x)
    )
    existingTriangles = (
        potentialByEdge
        .join(edgesByPair)
        .map(lambda x: (
            x[1][0],
            x[0][0],
            x[0][1]
        ))
    )
    triangleCount = (
        existingTriangles
        .map(lambda x: (x[0], 1))
        .reduceByKey(lambda a, b: a + b)
        .persist()
    )
    edgeCount = (
        allEdges
        .map(lambda x: (x[0], 1))
        .reduceByKey(lambda a, b: a + b)
        .map(lambda x: (
            x[0],
            (x[1] * (x[1] - 1)) // 2
        ))
        .persist()
    )
    clustering = (
        edgeCount
        .leftOuterJoin(triangleCount)
        .filter(lambda x: x[1][1] is not None)
        .map(lambda x: (
            x[0],
            x[1][1] / x[1][0]
        ))
        .persist()
    )
    writeRDD(
        clustering,
        "clusteringCoefficientByNode"
    )
    clusteringValues = clustering.map(lambda x: x[1])
    avgClustering = (
        clusteringValues
        .sum() / clusteringValues.count()
        if clusteringValues.count() > 0
        else 0
    )
    writeRDD(
        clustering.map(lambda x: ("nodeID", "clusteringCoefficient"))
        if False else
        s2bc_graphGrouping.allEdges.context.parallelize([
            ("avg", avgClustering)
        ]),
        "averageClusteringCoefficient"
    )
    clustering.unpersist()



    closedTriples = triangleCount.values().sum()
    totalTriangleCount = closedTriples // 3
    writeInt(
        totalTriangleCount,
        "totalTriangleCount"
    )

    totalTripleCount = edgeCount.values().sum()
    writeInt(
        totalTripleCount,
        "connectedTripleCount"
    )



    fractionOfTrianglesClosed = (
        closedTriples / totalTripleCount
        if totalTripleCount != 0
        else 0
    )
    writeRDD(
        s2bc_graphGrouping.allEdges.context.parallelize([
            ("fractionOfClosedTriples", fractionOfTrianglesClosed)
        ]),
        "fractionOfClosedTriples"
    )

    degrees = (
        allEdges
        .map(lambda x: (x[0], 1))
        .reduceByKey(lambda a, b: a + b)
    )
    degreeValues = degrees.values()
    numNodes = degrees.count()
    degreeSum = degreeValues.sum()
    avgDegree = (
        degreeSum / numNodes
        if numNodes != 0
        else 0
    )
    minDegree = (
        degreeValues.min()
        if numNodes != 0
        else 0
    )
    maxDegree = (
        degreeValues.max()
        if numNodes != 0
        else 0
    )
    print("numNodes:", numNodes)
    print("degreeSum:", degreeSum)
    print("avgDegree:", avgDegree)
    print("minDegree:", minDegree)
    print("maxDegree:", maxDegree)
