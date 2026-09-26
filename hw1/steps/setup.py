import sys

from pyspark import RDD
from pyspark.sql import SparkSession

spark: SparkSession
baseData: RDD # pyright:ignore[reportMissingTypeArgument]
PARTITIONCOUNT = 16

def run():
    datasource = "/hw1/data.txt" if len(sys.argv) < 2 else sys.argv[1]

    global spark, baseData

    spark = SparkSession.builder.getOrCreate()

    baseData = (
        spark.sparkContext
        .textFile(datasource)
        .filter(lambda line: not line.startswith("#"))
        .map(lambda line: line.split("\t"))
        .map(lambda x: (int(x[0]), int(x[1])))
    )
