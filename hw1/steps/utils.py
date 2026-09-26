# pyright: reportMissingTypeArgument=false

import sys
from pyspark import RDD

from . import setup

outputCount = 1 if len(sys.argv) < 3 else int(sys.argv[2])

# File operations assisted by ChatGPT

outputDict = {}

def _writeRDD(rdd: RDD, absoluteDest: str):
    outputDict[absoluteDest] = (
            rdd
            .coalesce(outputCount)
            .map(str)
            .collect()
            )



def writeRDD(rdd: RDD, dest: str):
    fpath = "/hw1/out/" + dest + "/"
    _writeRDD(rdd, dest)


def writeInt(i: int, dest: str):
    (
            setup.spark.sparkContext
            .parallelize([str(i)])
            .saveAsTextFile("/hw1/out/" + dest + "/")
            )


def writeChk(rdd: RDD, dest: str, generation: int):
    chkPath = (
            "/hw1/chk/" +
            dest +
            "_generation_" +
            str(generation)
            )

    (
            rdd
            .coalesce(outputCount)
            .map(lambda x: str(x[0]) + "," + str(x[1]))
            .saveAsTextFile(chkPath)
            )

    (
            setup.spark.sparkContext
            .parallelize([str(generation)])
            .coalesce(1)
            .saveAsTextFile(
                "/hw1/chk/" + dest + "_latest"
                )
            )


def mostRecentChk(dest: str) -> tuple[int, RDD | None]:
    latestPath = "/hw1/chk/" + dest + "_latest"

    try:
        generation = int(
                setup.spark.sparkContext
                .textFile(latestPath)
                .collect()[0]
                )

        savePath = (
                "/hw1/chk/" +
                dest +
                "_generation_" +
                str(generation)
                )

        rdd = (
                setup.spark.sparkContext
                .textFile(savePath)
                .map(lambda line: tuple(map(int, line.split(","))))
                )

        return generation, rdd

    except Exception:
        return -1, None
    
def printOutcomes():
    print("{")
    for k,v in outputDict.values():
        print("  " + str(k) + ": " + str(v))
    print("}")


