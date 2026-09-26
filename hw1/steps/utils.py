import sys
from pyspark import RDD

from . import setup

outputCount = 1 if len(sys.argv) < 3 else int(sys.argv[2])

# File operations assisted by ChatGPT

def _writeRDD(rdd: RDD, absoluteDest: str):
    (
        rdd
        .coalesce(outputCount)
        .map(str)
        .saveAsTextFile(absoluteDest)
    )


def writeRDD(rdd: RDD, dest: str):
    _writeRDD(rdd, "/hw1/out/" + dest + "/")


def writeInt(i: int, dest: str):
    (
        setup.spark.sparkContext
        .parallelize([str(i)])
        .saveAsTextFile("/hw1/out/" + dest + "/")
    )


def writeChk(rdd: RDD, dest: str, generation: int):
    checkpointPath = (
        "/hw1/checkpoint/" +
        dest +
        "_generation_" +
        str(generation)
    )

    (
        rdd
        .coalesce(outputCount)
        .map(lambda x: str(x[0]) + "," + str(x[1]) + "," + str(x[2]))
        .saveAsTextFile(checkpointPath)
    )

    (
        setup.spark.sparkContext
        .parallelize([str(generation)])
        .coalesce(1)
        .saveAsTextFile(
            "/hw1/checkpoint/" + dest + "_latest"
        )
    )


def mostRecentChk(dest: str) -> tuple[int, RDD | None]:
    latestPath = "/hw1/checkpoint/" + dest + "_latest"

    try:
        generation = int(
            setup.spark.sparkContext
            .textFile(latestPath)
            .collect()[0]
        )

        checkpointPath = (
            "/hw1/checkpoint/" +
            dest +
            "_generation_" +
            str(generation)
        )

        rdd = (
            setup.spark.sparkContext
            .textFile(checkpointPath)
            .map(lambda line: tuple(map(int, line.split(","))))
        )

        return generation, rdd

    except Exception:
        return -1, None
