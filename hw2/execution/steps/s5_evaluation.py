

from . import s3_train_baseline, s4_select_model

from . import s1_load_data


def run():
    bestParameters = s4_select_model.best
    full_training_set = s1_load_data.trainData.union(s1_load_data.validationData)

    classifier = (
            s3_train_baseline.getClassifier()
            .setNumTrees(bestParameters["numTrees"])
            .setMaxDepth(bestParameters["maxDepth"])
            .setMinInstancesPerNode(bestParameters["minInstancesPerNode"])
            )


