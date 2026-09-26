import steps.utils as utils
import steps.setup as setup
import steps.s1_task1 as s1
import steps.s2a_uniqueNodes as s2a
import steps.s2bc_graphGrouping as s2bc
import steps.s2de_clusteringCoefficient as s2de

setup.run()

s1.run()
s2a.run()
s2bc.run()
s2de.run()

utils.printOutcomes()
