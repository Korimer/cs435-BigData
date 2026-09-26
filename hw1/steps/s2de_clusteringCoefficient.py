
from . import s2bc_graphGrouping
from . import s1_task1

from .utils import writeFloat, writeInt

from .setup import PARTITIONCOUNT

class Triple:
    vertex: int
    edge1: int
    edge2: int
    def __init__(self, vertex: int, edge1: int, edge2: int):
        self.vertex,self.edge1,self.edge2 = (vertex,edge1,edge2)

def run():
    monodirectionalEdges = s1_task1.monodirectionalEdges
    bidirectionalEdges = s2bc_graphGrouping.bidirectionalEdges

    # a list of edges, which, if present in bidirectionalEdges, indicate the presence of a triangle
    allTriples = (
            bidirectionalEdges
            # nodeId, (neighbor1, neighbor2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            # Removes duplicates like (1,1) or (1,2) and (2,1)
            .filter(lambda x: x[1][0] < x[1][1])
            # nodeId, (nodeId, neighbor1, neighbor2)
            .map(lambda x: (x, Triple(x[0],x[1][0],x[1][1])))
            ).persist()

    # neighbor1, (nodeId, neighbor1, neighbor2)
    allTriples_adj = allTriples.map(lambda x: (x[1].edge1, x[1]))

    allTriangles = (
            allTriples_adj
            # nodeId, (vertex, edge2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            .filter(lambda x: x[1][0].edge2 == x[1][1])
            )

    #triangleCount = allTriangles.count()
    #tripleCount = potentialTrianges.count()

    #potentialTrianges.unpersist()

    writeInt(allTriangles.count(), "triangleCount")
    writeInt(allTriples.count(), "tripleCount")
    #writeFloat(triangleCount / tripleCount, "clusteringCoefficient")
