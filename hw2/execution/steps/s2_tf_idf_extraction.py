from typing import Any

from pyspark.ml import Estimator, Pipeline, Transformer
from pyspark.ml.feature import IDF, HashingTF, RegexTokenizer, StopWordsRemover
from pyspark.sql import DataFrame

from . import s1_load_data

from ..utils.printing import remember
from ..utils.timing import snap

validationFeatures: DataFrame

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
    global validationFeatures, trainFeatures

    model = Pipeline(stages=getPipelineStages()).fit(s1_load_data.trainData)
    remember("model stages", model.stages)

    row = model.transform(s1_load_data.trainData.limit(1)).first()

    # Claude assisted
    remember("2- model_sample_article", row["doc_id"]) # pyright: ignore[reportOptionalSubscript]
    remember("2- text excerpt", str(row["text"])[:300].replace("\n","\\n")) # pyright: ignore[reportOptionalSubscript]

    remember("2- tokens before stop-word removal", len(row["words"])) # pyright: ignore[reportOptionalSubscript]
    remember("2- tokens after stop-word removal", len(row["kept"])) # pyright: ignore[reportOptionalSubscript]
    remember("2- sample tokens before (first 20)", row["words"][:20]) # pyright: ignore[reportOptionalSubscript]
    remember("2- sample tokens after (first 20)", row["kept"][:20]) # pyright: ignore[reportOptionalSubscript]

    remember("2- feature vector dimension", row["features"].size) # pyright: ignore[reportOptionalSubscript]
    remember("2- nonzero features", row["features"].numNonzeros()) # pyright: ignore[reportOptionalSubscript]

    validationFeatures = model.transform(s1_load_data.validationData).cache()
    trainFeatures = model.transform(s1_load_data.trainData).cache()

    remember("2- time transpired", snap())

    remember("2- model stages", [type(s).__name__ for s in model.stages])
