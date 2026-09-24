import sys

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

from .utils import writeDF

datasource = "/hw1/data.txt" if len(sys.argv) == 1 else sys.argv[1]

spark = SparkSession.builder.getOrCreate()

baseData = (spark.read
            .option("sep", "\t")
            .option("comment", "#")
            .csv(datasource)
            .toDF("src","dst")
            .select(
                col("src").cast("long"),
                col("dst").cast("long")
                )
            ).persist()
writeDF(baseData,"base")
