from . import s2a_uniqueNodes
from . import s2bc_graphGrouping

from .utils import writeFloat, writeInt

from .setup import PARTITIONCOUNT

def run():
    bidirectionalEdges = s2bc_graphGrouping.bidirectionalEdges
    uniqueNodes = s2a_uniqueNodes.uniqueNodes

    # a list of edges, which, if present in bidirectionalEdges, indicate the presence of a triangle
    allTriples = (
            bidirectionalEdges
            # nodeId, (neighbor1, neighbor2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            # Removes duplicates like (1,1) or (1,2) and (2,1)
            .filter(lambda x: x[1][0] < x[1][1])
            # vertex, triangle(vertex, edge1, edge2)
            .map(lambda x: (x[0], (x[0],x[1][0],x[1][1])))
            ).persist()

    tripletCountByNode = (
            allTriples
            .map(lambda x: (x[0], 1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            )

    # edge1, triangle(vertex, edge1, edge2)
    allTriples_adj = allTriples.map(lambda x: (x[1][1], x[1]))

    allTriangles = (
            allTriples_adj
            # nodeId, (triangle, edge2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            .filter(lambda x: x[1][0][2] == x[1][1])
            ).persist()

    # nodeId, int
    triangleCountByNode = (
            allTriangles
            .map(lambda x: (x[0], 1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            ) 

    uniqueTriangleCount = allTriangles.count() // 3
    uniqueTripletCount = allTriples.count()
    writeInt(uniqueTriangleCount, "triangleCount")
    writeInt(uniqueTripletCount, "tripletCount")
    writeFloat((uniqueTriangleCount*3) / uniqueTripletCount, "fractionClosedTriangles")

    degreeByNode = (
            bidirectionalEdges
            .map(lambda x: (x[0],1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            )

    tripletCountByNodeAlt = (
            degreeByNode
            .map(lambda x: (
                x[0],
                ((x[1] * (x[1]-1)) // 2)
                ))
            )

    writeInt(degreeByNode.count(), "degreeByNodeCount")

    tripletCountByNode = (
            uniqueNodes
            .map(lambda x: (x,None))
            # nodeId, (None, tripletCount|None)
            .leftOuterJoin(tripletCountByNode)
            .map(lambda x: (x[0], 0 if x[1][1] is None else x[1][1]))
            ).persist()

    degreeEqualityCheck = (
            tripletCountByNodeAlt
            .join(tripletCountByNode)
            .filter(lambda x: x[1][0]!=x[1][1])
            )

    writeInt(degreeEqualityCheck.count(), "degreesUnequalToTripletCount")

    writeInt(tripletCountByNode.count(), "byNodeTripletCount")

    triangleCountByNode = (
            uniqueNodes
            # placeholder None so that the RDD is in (K,V) format
            .map(lambda x: (x,None))
            # nodeId, (None, triangleCnt|None)
            .leftOuterJoin(triangleCountByNode)
            .map(lambda x: (x[0], 0 if x[1][1] is None else x[1][1]))
            ).persist()

    writeInt(triangleCountByNode.count(), "byNodeTriangleCount")


    writeInt(uniqueTriangleCount, "triangleCount")
    #writeInt(totalTripletsSum, "tripletCount") # Use the sum of node triplets as the denominator
    #writeFloat((uniqueTriangleCount * 3) / totalTripletsSum, "fractionClosedTriangles")
