

from pyspark.ml import Pipeline

from ..utils.printing import remember

from . import s2_tf_idf_extraction, s3_train_baseline, s4_select_model

from . import s1_load_data

def evaluateOn(predictions, name):
    pass

def run():
    bestParameters = s4_select_model.best
    full_training_set = s1_load_data.trainData.union(s1_load_data.validationData)

    classifier = (
            s3_train_baseline.getClassifier()
            .setNumTrees(bestParameters["numTrees"])
            .setMaxDepth(bestParameters["maxDepth"])
            .setMinInstancesPerNode(bestParameters["minInstancesPerNode"])
            )

    stages = s2_tf_idf_extraction.getPipelineStages()
    stages.append(classifier)

    final_model = Pipeline(stages=stages).fit(full_training_set)

    predictions = final_model.transform(s1_load_data.testData).cache()

    remember("5- accuracy", evaluateOn(predictions, "accuracy"))
    remember("5- weighted precision", evaluateOn(predictions, "weightedPrecision"))
    remember("5- weighted recall", evaluateOn(predictions, "weightedRecall"))
    remember("5- weighted F1", evaluateOn(predictions, "f1"))
