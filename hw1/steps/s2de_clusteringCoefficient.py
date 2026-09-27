from . import s1_task1
from . import s2bc_graphGrouping

from .utils import writeFloat, writeInt

from .setup import PARTITIONCOUNT

TriangleType = tuple[int,tuple[int,int]]

def run():
    # nodeId, edge (contains u,v and v,u per edge)
    bidirectionalEdges = s2bc_graphGrouping.bidirectionalEdges
    # nodeId, edge (contains only edges u,v where u<v)
    monodirectionalEdges = s1_task1.monodirectionalEdges


    ### CALCULATE TRIANGLES
    potentialTrianges = (
            monodirectionalEdges
            # vertex, (edge1, edge2)
            .join(monodirectionalEdges, PARTITIONCOUNT)
            # Removes duplicates like (1,1) or (1,2) and (2,1)
            .filter(lambda x: x[1][0] < x[1][1])
            # edge1, (vertex, edge2)
            .map(lambda x: (x[1][0], (x[0],x[1][1])))
            ).persist()

    def sortTriangle(edge1: int, edge2: int, edge3: int) -> tuple[int,tuple[int,int]]:
        allEdges = (edge1, edge2, edge3)
        edgeSort = sorted(allEdges)
        return edgeSort[0], (edgeSort[1], edgeSort[2])

    uniqueTriangles = (
            potentialTrianges
            # edge1, ((vertex, edge2), edge2)
            .join(monodirectionalEdges, PARTITIONCOUNT)
            .filter(lambda x: x[1][0][1] == x[1][1])
            # u, (v, w)
            .map(lambda x: sortTriangle(
                x[1][0][0], # vertex
                x[0], # edge1
                x[1][1]) # edge2
                 )
            ).persist()
    triangleCount = uniqueTriangles.count()
    writeInt(triangleCount, "triangleCount")
    potentialTrianges.unpersist()

    def cycleTri(vertex: int, edges: tuple[int,int], cycle: int) -> tuple[int,tuple[int,int]]:
        triangle = (vertex, edges[0], edges[1])
        cycled = triangle[cycle:] + triangle[:cycle]
        sortedEdges = tuple(sorted(cycled[1:]))
        return cycled[0], sortedEdges # pyright:ignore[reportReturnType]

    triangleCycle1 = (
            uniqueTriangles
            .map(lambda x: cycleTri(x[0],x[1],1))
            )
    triangleCycle2 = (
            uniqueTriangles
            .map(lambda x: cycleTri(x[0],x[1],2))
            )

    trianglesPerNode = (
            uniqueTriangles
            .union(triangleCycle1)
            .union(triangleCycle2)
            ).persist()
    
    triangleCountPerNode = (
            trianglesPerNode
            .map(lambda x: (x[0], 1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            ).persist()

    writeInt(trianglesPerNode.count(), "tripleTriangleCount")
    writeInt(triangleCountPerNode.count(), "numNodesWithTriangles")

    ### CALCULATE TRIPLES
    edgesPerNode = (
            bidirectionalEdges
            .map(lambda x: (x[0], 1))
            .reduceByKey(lambda x,y: x+y) # pyright:ignore[reportArgumentType]
            )

    def triplesFromDegree(x: tuple[int,int]) -> tuple[int, int]:
        vertex = x[0]
        degree = x[1]
        return vertex, ((degree) * (degree-1)) // 2

    triplesPerNode = (
            edgesPerNode
            .map(triplesFromDegree)
            ).persist()

    nodesWithTriples = (
            triplesPerNode
            .filter(lambda x: x[1] != 0)
            )

    writeInt(triplesPerNode.count(), "nodesInTriplesPerNode")
    writeInt(nodesWithTriples.count(), "nodesWithNonzeroTriples")

    def computeClustering(x: tuple[int, tuple[int, int | None]]):
        vertex = x[0]
        tripleCount = x[1][0]
        triangleCount = x[1][1]
        if triangleCount is None:
            return vertex, 0.0

        return vertex, (triangleCount / tripleCount)

    clusteringPerNode = (
        triplesPerNode
        .leftOuterJoin(triangleCountPerNode)
        .map(computeClustering)
    )

    avgClusteringPerNode = (
        clusteringPerNode
        .map(lambda x: x[1])
        .mean()
    )

    writeFloat(avgClusteringPerNode, "avgClusteringByNode")

    totalTriples = (
        triplesPerNode
        .map(lambda x: x[1])
        .sum()
    )

    # dont count triangles as extra
    uniqueConnectedTriads = totalTriples - (2 * triangleCount)

    fractionClosedTriangles = float(triangleCount) / uniqueConnectedTriads

    writeFloat(fractionClosedTriangles, "fractionOfClosedTriangles")
