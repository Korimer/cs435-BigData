import sys
from pyspark.sql import DataFrame

from . import setup

outputCount = 1 if len(sys.argv) == 1 else int(sys.argv[2])

def writeDF(df: DataFrame, dest: str):
    # idk if the python version supports fstrings lol
    (df
     .coalesce(outputCount)
     .write
     .mode("overwrite")
     .option("header","true")
     .csv("/hw1/out/"+dest+"/")
     )

def writeInt(i: int, dest: str):
    (setup
     .spark
     .sparkContext
     .parallelize([i])
     .saveAsTextFile("/hw1/out/" + dest + "/")
    )
