from pyspark import RDD

from .mytypes import *
from .utils import writeInt
from . import setup

uniqueNodes: RDD[int]

def run():
    baseData = setup.baseData

    global uniqueNodes

    allNodes = (
        baseData
        .flatMap(lambda edge: [edge[0], edge[1]])
    )

    uniqueNodes = allNodes.distinct()
    writeInt(uniqueNodes.count(), "nodeCount")

    baseData.unpersist()
