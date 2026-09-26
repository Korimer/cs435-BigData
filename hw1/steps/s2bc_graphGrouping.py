from . import s1_task1
from .mytypes import *
from .utils import writeInt
from .setup import PARTITIONCOUNT

bidirectionalEdges: NodeToNeighbor

def run():
    uniqueEdges = s1_task1.uniqueEdges

    global bidirectionalEdges

    inverseUniqueEdges = uniqueEdges.map(
        lambda edge: (edge[1], edge[0])
    )
    bidirectionalEdges = (
        uniqueEdges
        .union(inverseUniqueEdges)
        # suggested to me, via google Gemini, for optimization
        .partitionBy(PARTITIONCOUNT, hash)
        .persist()
    )

    def same_groups(newGroups: NodeToGroup, oldGroups: NodeToGroup) -> bool:
        return newGroups.subtract(oldGroups).isEmpty()


    def propagate_groups(groupRDD: NodeToGroup) -> NodeToGroup:
        groupsViaEdges = (
                bidirectionalEdges
                # nodeID, (neighborID, groupID)
                .join(groupRDD)
                # neighborID, groupID
                .map(lambda x: (x[1][0], x[1][1]))
                )

        minimumGroups = (
                groupRDD
                # a whole lot of nodeID, groupID
                .union(groupsViaEdges)
                .reduceByKey(min, numPartitions=PARTITIONCOUNT)
                )

        return minimumGroups

    prevGroups = (
        bidirectionalEdges 
        # initial groupID == nodeID
        .map(lambda x: (x[0], x[0]))
    )
    prevGroups.localCheckpoint()

    curGroups = propagate_groups(prevGroups)
    curGroups.localCheckpoint()
    loopcount = 0
    while not same_groups(prevGroups, curGroups):
        if not curGroups.isLocallyCheckpointed() or not prevGroups.isLocallyCheckpointed():
            raise Exception("Inexplicably, the localCheckpoint failed")
        loopcount += 1
        prevGroups.unpersist()
        prevGroups = curGroups
        curGroups = propagate_groups(curGroups)
        curGroups.localCheckpoint()

        # diameter is 21, this prevents me from looping endlessly if my same_groups logic is screwy
        if loopcount == 22:
            raise Exception("looping too long!")

    prevGroups.unpersist()

    writeInt(loopcount, "finalLoopCount")

    idOfLargestGroup = (
            curGroups
            # groupID, count
            .map(lambda x: (x[1], 1)) 
            # groupID, count
            .reduceByKey(lambda x,y: (x+y)) # pyright:ignore[reportArgumentType]
            # groupID, count (sorted by count)
            .max(key=lambda x: x[1]) # pyright:ignore[reportArgumentType]
            )[0]

    largestGroupNodes = (
            curGroups
            .filter(lambda x: x[1] == idOfLargestGroup)
            )
    largestGroupNodes.localCheckpoint()
    
    writeInt(largestGroupNodes.count(), "nodeCountOfLargestGroup")
    curGroups.unpersist()

    largestGroupEdges = (
            bidirectionalEdges
            # nodeID, (groupID, neighborID)
            .join(largestGroupNodes)
            )

    writeInt(largestGroupEdges.count() // 2, "edgeCountOfLargestGroup")
    largestGroupNodes.unpersist()
