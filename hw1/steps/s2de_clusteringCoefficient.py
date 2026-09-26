from . import s1_task1

from .utils import writeInt

from .setup import PARTITIONCOUNT

def run():
    monodirectionalEdges = s1_task1.monodirectionalEdges

    # a list of edges, which, if present in bidirectionalEdges, indicate the presence of a triangle
    potentialTrianges = (
            monodirectionalEdges
            # nodeId, (neighbor1, neighbor2)
            .join(monodirectionalEdges, PARTITIONCOUNT)
            # Removes duplicates like (1,1) or (1,2) and (2,1)
            .filter(lambda x: x[1][0] < x[1][1])
            # neighbor1, neighbor2
            .map(lambda x: (x[1][0],x[1][1]))
            )

    allTriangles = (
            potentialTrianges
            # nodeId, (neighbor1, neighbor2)
            .join(monodirectionalEdges, PARTITIONCOUNT)
            .filter(lambda x: x[1][0] == x[1][1])
            )
    triangleCount = allTriangles.count()

    writeInt(triangleCount, "triangleCount")
