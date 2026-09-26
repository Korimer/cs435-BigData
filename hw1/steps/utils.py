import sys
from pyspark.sql import DataFrame, Row

from . import setup

outputCount = 1 if len(sys.argv) < 3 else int(sys.argv[2])

def _writeDF(df: DataFrame, absoluteDest: str):
    (df
     .coalesce(outputCount)
     .write
     .mode("overwrite")
     .option("header","true")
     .csv(absoluteDest)
     )


def writeDF(df: DataFrame, dest: str):
    _writeDF(df, "/hw1/out/" + dest + "/")
    # idk if the python version supports fstrings lol

def writeInt(i: int, dest: str):
    (setup
     .spark
     .sparkContext
     .parallelize([i])
     .saveAsTextFile("/hw1/out/" + dest + "/")
    )

def writeCheckpoint(df: DataFrame, dest: str, generation: int):
    _writeDF(
        df,
        "/hw1/checkpoint/" + dest + "_generation_" + str(generation)
    )

    (
        setup.spark.sparkContext
        .parallelize([str(generation)])
        .coalesce(1)
        .saveAsTextFile("/hw1/checkpoint/" + dest + "_latest")
    )

def mostRecentCheckpoint(dest: str) -> tuple[int, DataFrame | None]:
    latest_path = "/hw1/checkpoint/" + dest + "_latest"

    try:
        generation = int( setup.spark.read.text(latest_path).collect()[0]["value"] )
        df = setup.spark.read.option("header", "true").csv(
            "/hw1/checkpoint/" + dest + "_generation_" + str(generation)
        )
        return generation, df
    except Exception:
        return -1, None
