import pyspark.sql.functions as F

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier

from ..utils.printing import remember, rememberDf
from ..utils.timing import snap

from . import s1_load_data
from . import s2_tf_idf_extraction

def getClassifier():
    return RandomForestClassifier(
            labelCol="label",
            featuresCol="features",
            numTrees=20,
            maxDepth=5,
            featureSubsetStrategy="sqrt",
            minInstancesPerNode=1,
            maxBins=32,
            seed=42,
            )

def run():
    snap()
    all_stages = s2_tf_idf_extraction.getPipelineStages()
    all_stages.append(getClassifier())
    final_pipeline = Pipeline(stages=all_stages)

    majority_class = (
            s1_load_data.trainData
            .groupBy("label")
            .count()
            .orderBy(F.desc("count"))
            .first()
            )["label"] # pyright: ignore[reportOptionalSubscript]

    majority_predictions = (
            s1_load_data.validationData
            .withColumn("prediction", F.lit(float(majority_class)))
            )

    rememberDf("majority_predictions", majority_predictions)

    final_model = final_pipeline.fit(
        s1_load_data.trainData.union(s1_load_data.validationData)
        )
    remember("time transpired by part3:", snap())
