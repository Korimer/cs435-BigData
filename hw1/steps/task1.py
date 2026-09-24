from pyspark.sql.functions import col
import pyspark.sql.functions as F

from .init import baseData
from .utils import writeDF


noSelfLoops = baseData.filter(col("src") != col("dst")).persist()
writeDF(noSelfLoops, "noSelfLoops")
uniqueEdges = (noSelfLoops
               .select(
                   F.least("src","dst").alias("src"),
                   F.greatest("src","dst").alias("dst"),
                   )
               .distinct()
               .persist())
writeDF(uniqueEdges, "uniqueEdges")
noSelfLoops.unpersist()

