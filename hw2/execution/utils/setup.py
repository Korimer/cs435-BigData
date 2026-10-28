import pyspark.sql.functions as F

from pyspark.sql import DataFrame, SparkSession

from . import consts

spark: SparkSession
rawData: DataFrame

def setup():
    global spark, rawData
    spark = SparkSession.builder.getOrCreate()
    rawData = (spark.read
        .text(f"{consts.DATA_SOURCE}/*/*", wholetext=True)
        .withColumn("path", F.input_file_name())
               )
