import random
from .setup import PARTITIONCOUNT
from . import setup
from .utils import writeInt

from . import s2a_uniqueNodes
from . import s2bc_graphGrouping

def run_bfs_furthest(start_node, bidirectional_edges, sc):
    # Initialize with PARTITIONCOUNT slices
    frontier = sc.parallelize([(start_node, 0)], numSlices=PARTITIONCOUNT)
    visited = sc.parallelize([(start_node, 0)], numSlices=PARTITIONCOUNT)

    max_dist = 0
    furthest_nodes = [start_node]

    while True:
        next_frontier = (
                frontier
                .join(bidirectional_edges, PARTITIONCOUNT)  # Explicit partition count
                .map(lambda x: (x[1][1], x[1][0] + 1))
                )
        # Explicit partition count on subtraction and distinct
        new_nodes = next_frontier.subtractByKey(visited, PARTITIONCOUNT).distinct(PARTITIONCOUNT)

        if new_nodes.isEmpty():
            break

        current_max = new_nodes.map(lambda x: x[1]).max()
        if current_max > max_dist:
            max_dist = current_max
            furthest_nodes = new_nodes.filter(lambda x: x[1] == current_max).keys().collect()
        elif current_max == max_dist:
            furthest_nodes.extend(new_nodes.filter(lambda x: x[1] == current_max).keys().collect())

        visited = visited.union(new_nodes).persist()
        frontier = new_nodes.persist()
        frontier.count()  # Materialize RDD to prevent lineage stack overflow

    # Return the max distance and one of the furthest nodes found
    return max_dist, furthest_nodes[0] if furthest_nodes else start_node

def run():
    all_node_ids = s2a_uniqueNodes.uniqueNodes.collect()
    bidirectionalEdges = s2bc_graphGrouping.bidirectionalEdges
    sc = setup.spark.sparkContext

    # Run the heuristic a few times to find a stable diameter estimate
    possible_diameters = []
    for _ in range(3):
        start_node = random.choice(all_node_ids)
        _, node_v = run_bfs_furthest(start_node, bidirectionalEdges, sc)
        diameter, _ = run_bfs_furthest(node_v, bidirectionalEdges, sc)
        possible_diameters.append(diameter)

    # Take the minimum of the estimates, or fallback to the standard result
    final_diameter = min(possible_diameters)
    writeInt(final_diameter, "diameter")
