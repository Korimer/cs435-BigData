from pyspark import RDD

from .mytypes import *
from .utils import writeInt
from . import setup

uniqueNodes: RDD[int]
uniqueNodeCount: int

def run():
    baseData = setup.baseData

    global uniqueNodes, uniqueNodeCount

    allNodes = (
        baseData
        .flatMap(lambda edge: [edge[0], edge[1]])
    )

    uniqueNodes = allNodes.distinct()
    uniqueNodeCount = uniqueNodes.count()
    writeInt(uniqueNodeCount, "nodeCount")

    baseData.unpersist()
