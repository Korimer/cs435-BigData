from . import s2bc_graphGrouping

from .utils import writeFloat, writeInt

from .setup import PARTITIONCOUNT

def run():
    bidirectionalEdges = s2bc_graphGrouping.bidirectionalEdges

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

    # edge1, triangle(vertex, edge1, edge2)
    allTriples_adj = allTriples.map(lambda x: (x[1][1], x[1]))

    allTriangles = (
            allTriples_adj
            # nodeId, (triangle, edge2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            .filter(lambda x: x[1][0][2] == x[1][1])
            ).persist()

    uniqueTriangleCount = allTriangles.count() // 3
    uniqueTripletCount = allTriples.count()
    writeInt(uniqueTriangleCount, "triangleCount")
    writeInt(uniqueTripletCount, "tripletCount")
    writeFloat((uniqueTriangleCount*3) / uniqueTripletCount, "fractionClosedTriangles")

    triangleCountByNode = (
            allTriangles
            .map(lambda x: (x[0], 1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            )

    tripletCountByNode = (
            bidirectionalEdges
            .map(lambda x: (x[0], 1))
            .reduceByKey(lambda a, b: a + b) #pyright:ignore[reportArgumentType]
            .map(lambda x: (x[0], (x[1] * (x[1] - 1)) // 2))
            )

    def divideIfNotNone(x: tuple[int,tuple[int,int|None]]):
        vertex = x[0]
        tripletCnt = x[1][0]
        triangleCnt = 0 if x[1][1] is None else x[1][1]

        return vertex, triangleCnt / tripletCnt

    clusteringCoefficientByNode = (
            tripletCountByNode
            .filter(lambda x: x[1] != 0) # remove nodes with 0 triplets
            # nodeId, (triangleCnt, tripletCnt)
            .leftOuterJoin(triangleCountByNode, PARTITIONCOUNT)
            .map(divideIfNotNone)
            )

    clusteringCoefficientAvg = (
            clusteringCoefficientByNode
            .map(lambda x: x[1])
            .mean()
            )

    writeFloat(clusteringCoefficientAvg, "avgClusteringCoefficient")

