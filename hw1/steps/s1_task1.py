from pyspark import RDD

from . import setup
from .utils import writeRDD, writeInt

uniqueEdges: RDD[tuple[int,int]]

def run():
    baseData = setup.baseData
    writeRDD(baseData, "baseData")

    noSelfLoops = (
        baseData
        .filter(lambda edge: edge[0] != edge[1])
        .persist()
    )

    writeRDD(noSelfLoops, "noSelfLoops")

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

    writeRDD(uniqueEdges, "uniqueEdges")
    writeInt(uniqueEdges.count(), "edgeCount")

    noSelfLoops.unpersist()
