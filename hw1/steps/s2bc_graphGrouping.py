from pyspark import RDD

from . import s1_task1
from .utils import mostRecentChk, writeChk, writeRDD, writeInt
from . import setup

allEdges: RDD[tuple[int,int,int]]

def run():
    uniqueEdges = s1_task1.uniqueEdges
    global allEdges

    inverseUniqueEdges = uniqueEdges.map(
        lambda edge: (edge[1], edge[0])
    )
    allEdges = (
        uniqueEdges
        .union(inverseUniqueEdges)
        .map(lambda edge: (edge[0], edge[1], edge[0]))
        .persist()
    )
    writeInt(allEdges.count(), "allEdgesCount")
    def same_groups(prevRDD: RDD, curRDD: RDD):

        prevGroups = (
            prevRDD
            .map(lambda x: (x[0], x[2]))
        )
        curGroups = (
            curRDD
            .map(lambda x: (x[0], x[2]))
        )

        return prevGroups.subtract(curGroups).isEmpty()

    def propagate_groups(rdd):
        groups = (
            rdd
            .map(lambda x: (x[0], x[2]))
            .distinct()
        )

        neighborGroups = (
            rdd
            .map(lambda x: (x[1], x[0]))
            .join(groups)
            .map(lambda x: (x[1][0], x[1][1]))
        )

        newGroups = (
            groups
            .union(neighborGroups)
            .reduceByKey(min)
        )

        return (
            rdd
            .map(lambda x: (x[0], x))
            .join(newGroups)
            .map(lambda x: (
                x[1][0][0],
                x[1][0][1],
                x[1][1]
            ))
        )
    groupCheckpoint = "groupPropogationGeneration"
    initial_loopcount, curGroups = mostRecentChk(groupCheckpoint)
    if curGroups is None:
        curGroups = (
            allEdges
            .map(lambda x: (x[0], x[1], x[0]))
            .persist()
        )
        curGroups.count()
        loopcount = 0
    else:
        loopcount = initial_loopcount
        curGroups = curGroups.persist()
    prevGroups = propagate_groups(curGroups).persist()
    writeInt(curGroups.count(), "initialCurGroupCount")
    while not same_groups(prevGroups, curGroups):
        prevGroups.unpersist()
        prevGroups = curGroups
        curGroups = propagate_groups(curGroups).persist()
        curGroups.count()
        loopcount += 1
    if loopcount != initial_loopcount:
        writeChk(curGroups, groupCheckpoint, loopcount)
    groupedNodes = curGroups
    writeRDD(groupedNodes, "finalGroupList")
    groupCount = (
        groupedNodes
        .map(lambda x: x[2])
        .distinct()
        .count()
    )
    writeInt(groupCount, "numberOfGroups")


    groupSizes = (
        groupedNodes
        .map(lambda x: (x[2], 1))
        .reduceByKey(lambda a, b: a + b)
    )
    idOfLargestGroup = (
        groupSizes
        .takeOrdered(
            1,
            key=lambda x: (-x[1], x[0])
        )[0][0]
    )
    largestGroupEdges = (
        groupedNodes
        .filter(lambda x: x[2] == idOfLargestGroup)
        .persist()
    )

    numEdgesInLargestGroup = largestGroupEdges.count() // 2
    numNodesInLargestGroup = (
        largestGroupEdges
        .map(lambda x: x[0])
        .distinct()
        .count()
    )
    writeInt(idOfLargestGroup, "idOfLargestGroup")
    writeInt(numEdgesInLargestGroup, "numEdgesOfLargestGroup")
    writeInt(numNodesInLargestGroup, "numNodesOfLargestGroup")
    largestGroupEdges.unpersist()
