import sys
from pyspark.sql import DataFrame

from .setup import spark

outputCount = 1 if len(sys.argv) == 1 else int(sys.argv[2])

def writeDF(df: DataFrame, dest: str):
    # idk if the python version supports fstrings lol
    (df
     .coalesce(outputCount)
     .write
     .mode("overwrite")
     .option("header","true")
     .csv("/hw1/"+dest+"/")
     )

def writeInt(i: int, dest: str):
    spark.sparkContext.parallelize([int]).saveAsTextFile("/hw1/" + dest + "/") 
