import execution.utils.setup as setup
import execution.utils.printing as printing

import execution.steps.s1_load_data as s1
import execution.steps.s2_tf_idf_extraction as s2
import execution.steps.s3_train_baseline as s3
import execution.steps.s4_tune_hyperparameters as s4a
import execution.steps.s4_select_model as s4b
import execution.steps.s5_evaluation as s5

setup.setup()

steps = [ s1, s2, s3, s4a,]# s4b, s5 ]
for step in steps: step.run()

printing.printRemembered()
