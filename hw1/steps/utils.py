import sys
from pyspark.sql import DataFrame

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
