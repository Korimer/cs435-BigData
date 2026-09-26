from . import s1_task1
from . import s2a_uniqueNodes
from . import s2bc_graphGrouping

from .utils import writeFloat, writeInt

from .setup import PARTITIONCOUNT

def run():
    bidirectionalEdges = s2bc_graphGrouping.bidirectionalEdges
    # nodeId, edge
    monodirectionalEdges = s1_task1.monodirectionalEdges
    uniqueNodes = s2a_uniqueNodes.uniqueNodes

    potentialTrianges = (
            monodirectionalEdges
            # nodeId, (edge1, edge2)
            .join(monodirectionalEdges, PARTITIONCOUNT)
            # Removes duplicates like (1,1) or (1,2) and (2,1)
            .filter(lambda x: x[1][0] < x[1][1])
            # edge1, (vertex, edge2)
            .map(lambda x: (x[1][0], (x[0],x[1][1])))
            )

    allTriangles = (
            potentialTrianges
            # edge1, ((vertex, edge2), edge2)
            .join(monodirectionalEdges, PARTITIONCOUNT)
            .filter(lambda x: x[1][0][1] == x[1][1])
            # vertex, (edge1, edge2)
            .map(lambda x: (x[1][0][0], (x[0],x[1][1])))
            )
    triangleCount = allTriangles.count()

    writeInt(triangleCount, "triangleCount")
