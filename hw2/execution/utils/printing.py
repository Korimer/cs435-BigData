# pyright: reportMissingTypeArgument=false

import sys
from typing import Any
from pyspark import RDD

outputCount = 1 if len(sys.argv) < 3 else int(sys.argv[2])

outputDict: dict[str,Any] = {}

def writeInt(i: int, dest: str):
    outputDict[dest] = i

def writeFloat(i: float, dest: str):
    outputDict[dest] = i
    
def printOutcomes():
    print("{")
    for k,v in outputDict.items():
        print("  " + str(k) + ": " + str(v))
    print("}")


