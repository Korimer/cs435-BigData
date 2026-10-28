from pyspark.sql import DataFrame
import pyspark.sql.functions as F

from ..utils import setup
from ..utils import printing
from ..utils import consts

from ..utils.timing import snap

testData: DataFrame
trainData: DataFrame
validationData: DataFrame

ALL_CATEGORIES = [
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
]


def nth_from_right(n: int):
    sn = str(n-1)
    return F.regexp_extract(
            "path",
            r"\/([^\/]+)(\/[^\/]+){"+sn+"}$",
            1
            )

# path looks like /hw2/in/20news-bydate-test/talk.religion.misc/99999
# nth_from_right(1) = talk.religion.misc
# nth_from_right(2) = 20news-bydate-test

def run():
    id_labels = [ (ALL_CATEGORIES[i], float(i)) for i in range(len(ALL_CATEGORIES)) ]
    label_df = setup.spark.createDataFrame(id_labels).toDF("category", "label")

    partitionedData = (
            setup.rawData
            .withColumn("file_name", nth_from_right(1))
            .withColumn("category", nth_from_right(2))
            .withColumn("source_set", nth_from_right(3))
            .withColumn("doc_id", F.concat_ws("/", "category", "file_name"))
            .join(F.broadcast(label_df), "category")
            .drop("path")
            .withColumnRenamed("value","text")
            ).cache()

    global testData, trainData, validationData

    testData  = (
            partitionedData
            .filter(F.col("source_set") == "20news-bydate-test")
            .drop("source_set")
            )
    trainData, validationData = (
            partitionedData
            .filter(F.col("source_set") == "20news-bydate-train")
            .drop("source_set")
            .randomSplit([.8,.2],seed=consts.SEED)
            )


    testData = testData.cache()
    trainData = trainData.cache()
    validationData = validationData.cache()
    _ = partitionedData.unpersist()

    printing.rememberDf("testData", testData)
    printing.rememberDf("trainData", trainData)
    printing.rememberDf("validationData", validationData)

    printing.remember("time transpired by part1:", snap())
