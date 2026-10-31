from pyspark.errors import AnalysisException
from pyspark.sql import DataFrame
import pyspark.sql.functions as F

from ..utils import setup
from ..utils import printing
from ..utils import consts

from ..utils.timing import snap

testData: DataFrame
trainData: DataFrame
validationData: DataFrame

CHECKPOINT_NAMES = ["train", "test", "validate"]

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

CATEGORIES_WITH_LABELS = [ (ALL_CATEGORIES[i], float(i)) for i in range(len(ALL_CATEGORIES)) ]


def nth_from_right(n: int):
    sn = str(n-1)
    return F.regexp_extract(
            "path",
            r"\/([^\/]+)(\/[^\/]+){"+sn+"}$",
            1
            )

def ctgCnt(df: DataFrame) -> int:
    return df.select("category").distinct().count()

# path looks like /hw2/in/20news-bydate-test/talk.religion.misc/99999
# nth_from_right(1) = talk.religion.misc
# nth_from_right(2) = 20news-bydate-test

def cpPath(name: str):
    return f"{consts.CHECKPOINT_SOURCE}/{name}"

def checkpoint_exists() -> bool:
    for name in CHECKPOINT_NAMES:
        try:
            setup.spark.read.parquet(cpPath(name))
        except AnalysisException:
            return False
    return True

def run():
    global testData, trainData, validationData

    has_checkpoint = checkpoint_exists()

    if not has_checkpoint:
        id_labels = CATEGORIES_WITH_LABELS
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
                .repartition(consts.PARTITIONCOUNT)
                ).cache()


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

        testData.write.parquet(cpPath("test"))
        trainData.write.parquet(cpPath("train"))
        validationData.write.parquet(cpPath("validate"))

        _ = partitionedData.unpersist()

    testData = setup.spark.read.parquet(cpPath("test"))
    trainData = setup.spark.read.parquet(cpPath("train"))
    validationData = setup.spark.read.parquet(cpPath("validate"))

    testData = testData.cache()
    trainData = trainData.cache()
    validationData = validationData.cache()


    printing.remember(
            "1- train, test, and validation category counts",
            f"{ctgCnt(trainData)}/{ctgCnt(testData)}/{ctgCnt(validationData)}"
            )

    printing.remember(
            "1- num overlapping document ids on train/validate",
            trainData.join(validationData, "doc_id", how="inner").count()
            )
    
    printing.remember(
            "1- train, test, and validation row counts",
            f"{trainData.count()}/{testData.count()}/{validationData.count()}"
            )

    printing.rememberDf("1- example testData", testData.limit(1))
    #printing.rememberDf("1- trainData", trainData)
    #printing.rememberDf("1- validationData", validationData)

    printing.remember("1- time transpired by part1", snap())

    dist = None
    for name, df in [("train", trainData), ("validation", validationData), ("test", testData)]:
        counts = df.groupBy("category").count().withColumnRenamed("count", name)
        dist = counts if dist is None else dist.join(counts, "category", "outer")
    printing.rememberDf("1- class distribution", dist.na.fill(0).orderBy("category"))

    n_train, n_val = trainData.count(), validationData.count()
    printing.remember("1- validation fraction of official train", n_val / (n_train + n_val))

    # schemas
    printing.remember("1- raw data schema", setup.rawData.schema.simpleString())
    printing.remember("1- final dataframe schema", trainData.schema.simpleString())

    # save split assignments
    assignments = (
        trainData.select("doc_id", F.lit("train").alias("split"))
        .unionByName(validationData.select("doc_id", F.lit("validation").alias("split")))
        .unionByName(testData.select("doc_id", F.lit("test").alias("split")))
    )
    assignments.coalesce(1).write.mode("overwrite").csv(cpPath("split_assignments"), header=True)
    printing.remember("1- split assignments saved to", cpPath("split_assignments"))
