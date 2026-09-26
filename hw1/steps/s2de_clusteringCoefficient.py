from .utils import writeInt

from . import s2bc_graphGrouping
from .setup import PARTITIONCOUNT

def run():
    bidirectionalEdges = s2bc_graphGrouping.bidirectionalEdges

    # a list of edges, which, if present in bidirectionalEdges, indicate the presence of a triangle
    potentialTrianges = (
            bidirectionalEdges
            # nodeId, (neighbor1, neighbor2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            # Removes duplicates like (1,1) or (1,2) and (2,1)
            .filter(lambda x: x[1][0] < x[1][1])
            # neighbor1, neighbor2
            .map(lambda x: (x[1][0],x[1][1]))
            )

    allTriangles = (
            potentialTrianges
            # nodeId, (neighbor1, neighbor2)
            .join(bidirectionalEdges, PARTITIONCOUNT)
            .filter(lambda x: x[1][0] == x[1][1])
            )
    triangleCount = allTriangles.count() // 3

    writeInt(triangleCount, "triangleCount")
