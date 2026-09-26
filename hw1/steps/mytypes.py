from pyspark import RDD

# nodeID, groupID
NodeToGroup = RDD[tuple[int,int]]
# nodeID, neighborID
NodeToNeighbor = RDD[tuple[int,int]]

