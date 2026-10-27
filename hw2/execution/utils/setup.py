import pyspark.sql.functions as F

from pyspark.sql import DataFrame, SparkSession

spark: SparkSession
rawData: DataFrame
PARTITIONCOUNT = 16
DATA_SOURCE = "/hw2/in"

def setup():
    global spark, rawData
    spark = SparkSession.builder.getOrCreate()
    rawData = (spark.read
        .text(f"{DATA_SOURCE}/*/*", wholetext=True)
        .withColumn("path", F.input_file_name())
               )
