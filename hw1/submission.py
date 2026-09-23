from datetime import datetime, date
from os import read
import sys
import pandas as pd
from pyspark.sql import Row
from pyspark.sql import SparkSession
import numpy as np

datasource = "hw1/data.txt" if len(sys.argv) == 1 else sys.argv[1]

with open(datasource, "r") as file:
    all_lines = file.readlines()
    splitfile = [ line.strip().split("\t") for line in all_lines ]


spark = SparkSession.builder.getOrCreate()
df = spark.createDataFrame([
    Row(a=line[0], b=line[1])
    for line in splitfile
])
df.write.csv("/hw1/out")


with open("myfile","w") as lol:
    lol.write("hi")

print(df)
