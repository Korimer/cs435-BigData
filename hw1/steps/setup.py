import sys

from pyspark.sql import DataFrame
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark: SparkSession
baseData: DataFrame

def run():
    datasource = "/hw1/data.txt" if len(sys.argv) < 2 else sys.argv[1]

    global spark, baseData

    spark = SparkSession.builder.getOrCreate()
    rdd = (
        spark.sparkContext.textFile(datasource)
        .filter(lambda line: not line.startswith("#"))
        .map(lambda line: line.split("\t"))
        .map(lambda x: (int(x[0]), int(x[1])))
    )
    baseData = spark.createDataFrame(rdd, ["src", "dst"])
