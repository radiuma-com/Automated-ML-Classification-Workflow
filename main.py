"""
Main entry point for the Automated ML Classification Workflow.

The original project was a single script consisting of 25 logical sections
run one after another at top level. To keep the behavior 100% identical,
main.py executes each module file in order inside ONE shared namespace
(globals()), exactly like the original top-level script did. No logic was
changed -- the code in each module is copied verbatim from the original
file (only a small header comment was added at the top of each module).

How it works:
  1. run_pipeline() reads each module_XX_*.py file from the "modules"
     folder located next to this file. Paths are resolved relative to
     main.py's own location, so you can run "python main.py" from any
     working directory.
  2. Each module is compiled and exec()uted into the shared namespace,
     in order 01 -> 25, so names defined in earlier sections are visible
     to later sections, exactly as in the original script.

Optional: you can also import a single module normally, e.g.

    from modules.module_13_classifier_configuration import *

but note that the modules were written to run sequentially as one script,
so running the full pipeline via main.py is the supported way to use it.
"""
import os
import sys

MODULES = [
    "module_01_drive_setup",
    "module_02_user_dataset_settings",
    "module_03_output_configuration",
    "module_04_pipeline_control",
    "module_05_hyperparameter_configuration",
    "module_06_imports_libraries",
    "module_07_data_preparation_setup",
    "module_08_excel_reporting_helpers",
    "module_09_evaluation_autoencoder_helpers",
    "module_10_feature_selection_methods",
    "module_11_feature_extraction_methods",
    "module_12_method_registry_mapping",
    "module_13_classifier_configuration",
    "module_14_active_feature_methods",
    "module_15_dataset_loading_cleaning",
    "module_16_train_test_preprocessing",
    "module_17_dataset_preprocessing_reporting",
    "module_18_outcome_handling_cv_setup",
    "module_19_feature_stage_execution",
    "module_20_hyperopt_classifier_setup",
    "module_21_kfold_training",
    "module_22_model_evaluation_metrics",
    "module_23_results_aggregation_summary",
    "module_24_final_excel_reporting",
    "module_25_pipeline_completion_checks",
]


def run_pipeline():
    """Execute all 25 modules sequentially in a single shared namespace."""
    namespace = globals()
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modules")
    for name in MODULES:
        path = os.path.join(base, name + ".py")
        with open(path, "r", encoding="utf-8") as f:
            code = f.read()
        print(f"Running {name} ...")
        exec(compile(code, path, "exec"), namespace)


if __name__ == "__main__":
    run_pipeline()
