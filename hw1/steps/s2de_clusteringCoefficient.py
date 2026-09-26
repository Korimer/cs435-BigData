from . import s1_task1
from . import s2a_uniqueNodes
from . import s2bc_graphGrouping

from .utils import writeFloat, writeInt

from .setup import PARTITIONCOUNT

def run():
    bidirectionalEdges = s2bc_graphGrouping.bidirectionalEdges
    monodirectionalEdges = s1_task1.monodirectionalEdges
    uniqueNodes = s2a_uniqueNodes.uniqueNodes

    # a list of edges, which, if present in bidirectionalEdges, indicate the presence of a triangle
    allTriplets = (
            bidirectionalEdges
            # vertex, (edge1, edge2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            # Removes duplicates like (1,1) or (1,2) and (2,1)
            .filter(lambda x: x[1][0] < x[1][1])
            # vertex, triangle(vertex, edge1, edge2)
            .map(lambda x: (x[0], (x[0],x[1][0],x[1][1])))
            ).persist()

    # vertex, 
    tripletCountByNode = (
            allTriplets
            .map(lambda x: (x[0], 1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            )

    # edge1, triangle(vertex, edge1, edge2)
    allTriplets_adj = allTriplets.map(lambda x: (x[1][1], x[1]))

    allTriangles = (
            allTriplets_adj
            # nodeId, (triangle, edge2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            # x[0] = edge1 of triangle
            # x[1][0][2] = edge2 of triangle
            # x[1][1] = edge2 of bidirectionalEdges
            # thus we're checking if edge1, edge2 of the triangle exists in bidirectionalEdges
            .filter(lambda x: x[1][0][2] == x[1][1])
            # x[1][0][0] = vertex of triangle
            .map(lambda x: (x[1][0][2], x[1]))
            ).persist()

    # nodeId, int
    triangleCountByNode = (
            allTriangles
            .map(lambda x: (x[0], 1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            ) 

    uniqueTriangleCount = allTriangles.count() // 3
    uniqueTripletCount = allTriplets.count() // 3
    writeInt(uniqueTriangleCount, "triangleCount")
    writeInt(uniqueTripletCount, "tripletCount")
    writeFloat((uniqueTriangleCount*3) / uniqueTripletCount, "fractionClosedTriangles")


    tripletCountByNodeWithDefault = (
            uniqueNodes
            .map(lambda x: (x,None))
            # nodeId, (None, tripletCount|None)
            .leftOuterJoin(tripletCountByNode)
            .map(lambda x: (x[0], 0 if x[1][1] is None else x[1][1]))
            ).persist()

    writeInt(tripletCountByNode.count(), "byNodeTripletCount")
    writeInt(tripletCountByNodeWithDefault.count(), "byNodeTripletCountWithDefault")


    triangleCountByNodeWithDefault = (
            uniqueNodes
            # placeholder None so that the RDD is in (K,V) format
            .map(lambda x: (x,None))
            # nodeId, (None, triangleCnt|None)
            .leftOuterJoin(triangleCountByNode)
            .map(lambda x: (x[0], 0 if x[1][1] is None else x[1][1]))
            ).persist()

    writeInt(triangleCountByNode.count(), "byNodeTriangleCount")
    writeInt(triangleCountByNodeWithDefault.count(), "byNodeTriangleCountWithDefault")

    def computeClustering(x: tuple[int, tuple[int,int]]):
        vertex = x[0]
        connectedTripleCount = x[1][0]
        tripleCount = x[1][1]
        if tripleCount == 0:
            clustering = 0
        else:
            clustering = (connectedTripleCount*2) / tripleCount
        return (vertex, clustering)

    # clustering attempts

    clusteringByNode = (
        triangleCountByNodeWithDefault
        .join(tripletCountByNodeWithDefault)
        # filter nonzero divisor
        .map(computeClustering)
    )

    clusteringAverage = (
        clusteringByNode
        .map(lambda x: x[1])
        .mean()
    )

    clusteringByNodeFilter = (
        triangleCountByNodeWithDefault
        .join(tripletCountByNodeWithDefault)
        # filter nonzero divisor
        .filter(lambda x: x[1][1] > 0)
        .map(computeClustering)
    )

    clusteringAverageFilter = (
        clusteringByNodeFilter
        .map(lambda x: x[1])
        .mean()
    )

    writeFloat(clusteringAverage, "clusteringAverage")
    writeFloat(clusteringAverageFilter, "clusteringAverageWithFilter")

    # sanity check
    degreeByNode = (
            bidirectionalEdges
            .map(lambda x: (x[0],1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            )

    writeInt(degreeByNode.count(), "degreeByNodeCount")

    tripletCountByNodeAlt = (
            degreeByNode
            .map(lambda x: (
                x[0],
                ((x[1] * (x[1]-1)) // 2)
                ))
            )

    degreeEqualityCheck = (
            tripletCountByNodeAlt
            .leftOuterJoin(tripletCountByNodeWithDefault)
            .filter(lambda x: x[1][0]!=x[1][1])
            )
    degreeEqualityCheck2 = (
            tripletCountByNodeWithDefault
            .leftOuterJoin(tripletCountByNodeAlt)
            .filter(lambda x: x[1][0]!=x[1][1])
            )

    writeInt(degreeEqualityCheck.count(), "degreesUnequalToTripletCount")
    writeInt(degreeEqualityCheck2.count(), "degreesUnequalToTripletCount2")
