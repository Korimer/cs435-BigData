from pyspark import RDD

from . import setup
from .mytypes import *
from .utils import writeInt

monoDirectionalEdges: NodeToNeighbor

def run():
    baseData = setup.baseData

    noSelfLoops = (
        baseData
        .filter(lambda edge: edge[0] != edge[1])
        .persist()
    )

    global uniqueEdges

    uniqueEdges = (
        noSelfLoops
        .map(lambda edge: (
            min(edge[0], edge[1]),
            max(edge[0], edge[1])
        ))
        .distinct()
        .persist()
    )

    writeInt(uniqueEdges.count(), "edgeCount")

    noSelfLoops.unpersist()
