from numpy import partition
from pyspark.sql import DataFrame
import pyspark.sql.functions as F

from ..setup import rawData, spark


partitionedData: DataFrame

ALL_LABELS = spark.sparkContext.parallelize([
    "alt.atheism",
    "comp.graphics",
    "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware",
    "comp.sys.mac.hardware",
    "comp.windows.x",
    "misc.forsale",
    "rec.autos",
    "rec.motorcycles",
    "rec.sport.baseball",
    "rec.sport.hockey",
    "sci.crypt",
    "sci.electronics",
    "sci.med",
    "sci.space",
    "soc.religion.christian",
    "talk.politics.guns",
    "talk.politics.mideast",
    "talk.politics.misc",
    "talk.religion.misc",
]).toDF("category")


def nth_from_right(n: int):
    sn = str(n-1)
    return F.regexp_extract(
            "path",
            r"\/([^\/]+)(\/[^\/]+){"+sn+"}$",
            n
            )

# path looks like /hw2/in/20news-bydate-test/talk.religion.misc
# nth_from_right(1) = talk.religion.misc
# nth_from_right(2) = 20news-bydate-test

def run():
    partitionedData = (
            rawData
            .withColumn("category", nth_from_right(1))
            .withColumn("file_name", nth_from_right(2))
            .withColumn("doc_id", F.concat_ws("/", "category", "file_name"))
            #.withColumn("title", F.get(F.split("value", "\n", 2), 0))
            #.join(F.broadcast(ALL_LABELS), "category")
            #.select("doc_id", "category", "label", "title", F.col("value").alias("text")) # Declares which columns we want to keep, and what we want to call them
            #.cache())

    train_ids, validation_ids, test_ids = ids.randomSplit([.6, .2, .2] , seed = 42)

