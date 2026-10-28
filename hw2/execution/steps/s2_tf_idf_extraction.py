from typing import Any, Union

from pyspark.ml import Estimator, Pipeline, Transformer
from pyspark.ml.feature import IDF, HashingTF, RegexTokenizer, StopWordsRemover
from pyspark.sql import DataFrame

from . import s1_load_data

from ..utils.printing import remember
from ..utils.timing import snap

validFeatures: DataFrame

def getPipelineStages() -> list[Estimator[Any]|Transformer]:
    return [
            RegexTokenizer(
                inputCol="text",
                outputCol="words",
                pattern=r"\w+", # 1+ word characters
                gaps=False,
                toLowercase=True,
                minTokenLength=2,
                ),
            StopWordsRemover(
                inputCol="words",
                outputCol="kept",
                ),
            HashingTF(
                inputCol="kept",
                outputCol="counts",
                numFeatures=4096,
                binary=False,
                ),
            IDF(
                inputCol="counts",
                outputCol="features",
                minDocFreq=2,
                ),
            ]


def run():
    model = Pipeline(stages=getPipelineStages()).fit(s1_load_data.trainData)
    printing.remember("model stages", model.stages)

    row = model.transform(s1_load_data.trainData.limit(1)).first()

    # Claude assisted
    remember("model_sample_article", row["doc_id"])
    remember("text excerpt", row["text"][:300])

    remember("tokens before stop-word removal", len(row["words"]))
    remember("tokens after stop-word removal", len(row["kept"]))
    remember("sample tokens before (first 20)", row["words"][:20])
    remember("sample tokens after (first 20)", row["kept"][:20])

    remember("feature vector dimension", row["features"].size)
    remember("nonzero features", row["features"].numNonzeros())

    global validFeatures
    validFeatures = model.transform(s1_load_data.validationData).cache()

    printing.remember("time transpired by part2:", snap())
