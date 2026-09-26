from pyspark import RDD

from .mytypes import *
from .utils import writeRDD, writeInt
from . import setup

uniqueNodes: RDD[int]

def run():
    baseData = setup.baseData

    global uniqueNodes

    allNodes = (
        baseData
        .flatMap(lambda edge: [edge[0], edge[1]])
        .persist()
    )

    writeRDD(allNodes, "allNodes")

    baseData.unpersist()

    uniqueNodes = allNodes.distinct()

    writeRDD(uniqueNodes, "uniqueNodes")
    writeInt(uniqueNodes.count(), "nodeCount")

    allNodes.unpersist()
