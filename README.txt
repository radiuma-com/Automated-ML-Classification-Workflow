================================================================================
                 AUTOMATED ML CLASSIFICATION WORKFLOW
================================================================================

Repository: https://github.com/radiuma-com/Automated-ML-Classification-Workflow

--------------------------------------------------------------------------------
1. OVERVIEW
--------------------------------------------------------------------------------

This project is an end-to-end automated machine learning (ML) classification
pipeline for tabular datasets (for example, medical or clinical data stored in
Excel files). You give it a training dataset and, with very little editing, it
performs the entire modeling workflow for you:

  * Loads your dataset and cleans it (missing values, text-to-number columns,
    ID columns, etc.).
  * Performs automated FEATURE SELECTION with more than 70 methods, including
    chi-square, mutual information, ANOVA F-test, Lasso, Elastic Net, recursive
    feature elimination (RFE), Boruta, ReliefF, mRMR, a genetic algorithm, and many statistical tests.
  * Performs automated FEATURE EXTRACTION (dimensionality reduction), including
    PCA, ICA, t-SNE, UMAP, and neural-network autoencoders.
  * Trains and tunes MULTIPLE CLASSIFIERS, including Logistic Regression,
    Random Forest, XGBoost, LightGBM, Support Vector Machine (SVM), Multi-Layer
    Perceptron (MLP), Gradient Boosting, and ensembles such as Stacking and
    Soft-Voting.
  * Runs K-FOLD CROSS-VALIDATION with hyperparameter tuning
    (RandomizedSearchCV), so results are robust instead of depending on one
    lucky train/test split.
  * Evaluates every model with accuracy, precision, recall, F1-score, AUC,
    and confusion matrices.
  * Writes all results into a single, ready-to-share EXCEL report.

    Glossary (quick definitions):
    - Feature: an input column used to predict the outcome.
    - Feature selection: choosing the most useful input columns.
    - Feature extraction: creating new combined columns (fewer, smarter ones).
    - Classifier: a model that predicts a category (e.g., "sick" / "healthy").
    - Cross-validation: repeated training/testing on different data slices.
    - Hyperparameters: model settings chosen before training.
    - AUC: a 0-1 score measuring how well the model ranks cases.

--------------------------------------------------------------------------------
2. HOW IT WORKS
--------------------------------------------------------------------------------

The original project was one long script with 25 logical sections. It has been
split into 25 module files (modules/module_01 ... module_25). The module
files keep the code exactly as it was; main.py simply executes them one after
another, in order, inside a single shared namespace -- identical to running the
original single-file script top to bottom.

Pipeline flow in execution order:

  01. Google Drive setup ............ optional Drive path setup (useful in
                                      Google Colab; harmless elsewhere).
  02. User dataset settings ......... YOU EDIT THIS: train dataset path and
                                      sheet, external test dataset, test
                                      portion.
  03. Output configuration .......... YOU EDIT THIS: results folder and output
                                      Excel file naming.
  04. Pipeline control .............. choose scenario 1-5 (raw data only,
                                      feature selection, feature extraction,
                                      or combinations of both).
  05. Hyperparameter configuration .. YOU EDIT THIS: the big central settings
                                      block (analysis mode, number of folds,
                                      number of features, which selection /
                                      extraction methods and classifiers to
                                      use, search spaces, and so on).
  06. Imports / libraries ........... imports all required libraries and
                                      AUTO-INSTALLS any that are missing.
  07. Data preparation & train/test setup .. reads the dataset, defines train
                                      and test sets (external file or a
                                      percentage split).
  08. Excel reporting helpers ....... helper functions for writing sheets to
                                      the results workbook.
  09. Evaluation & autoencoder helpers .. metric helpers and the autoencoder
                                      building blocks.
  10. Feature selection methods ..... implementations of the 70+ selection
                                      methods.
  11. Feature extraction methods .... implementations of PCA, ICA, t-SNE,
                                      UMAP, autoencoders, etc.
  12. Method registry mapping ....... maps method names / IDs to their
                                      functions.
  13. Classifier configuration ...... defines the classifiers and their
                                      hyperparameter search spaces.
  14. Active feature methods ........ resolves which feature methods are
                                      actually enabled for this run.
  15. Dataset loading & cleaning .... loads the Excel file and cleans it.
  16. Train/test preprocessing ...... fits preprocessing on training data and
                                      applies it to test data.
  17. Dataset & preprocessing reporting .. writes dataset and preprocessing
                                      summaries to the report.
  18. Outcome handling & CV setup ... handles the target/outcome column and
                                      builds the cross-validation splitter.
  19. Feature stage execution ....... runs the enabled selection / extraction
                                      stages according to the scenario.
  20. Hyperparameter optimization & classifier setup .. sets up classifiers
                                      with RandomizedSearchCV search spaces.
  21. K-fold training ............... trains every classifier on every fold.
  22. Model evaluation & metrics .... computes accuracy, precision, recall,
                                      F1, AUC, and confusion matrices.
  23. Results aggregation & summary .. collects fold results into summary
                                      tables.
  24. Final Excel reporting ......... writes all results to the Excel report.
  25. Pipeline completion checks .... verifies that every expected stage and
                                      sheet completed successfully.

--------------------------------------------------------------------------------
3. REQUIREMENTS
--------------------------------------------------------------------------------

  * Python 3.8 or newer.

Module 06 (imports/libraries) automatically installs any missing packages on
first run, including: numpy, pandas, scikit-learn, xgboost, lightgbm,
imbalanced-learn, boruta, scipy, skrebate, statsmodels, openpyxl, and
umap-learn.

If you prefer to install everything manually, run this one-liner:

  pip install numpy pandas scikit-learn xgboost lightgbm imbalanced-learn boruta scipy skrebate statsmodels openpyxl umap-learn

--------------------------------------------------------------------------------
4. INSTALLATION
--------------------------------------------------------------------------------

Step 1 -- Clone the repository:

  git clone https://github.com/radiuma-com/Automated-ML-Classification-Workflow.git
  cd Automated-ML-Classification-Workflow

Step 2 (optional but recommended) -- Create a virtual environment:

  python -m venv venv

  Activate it:
    Windows:            venv\Scripts\activate
    macOS / Linux:      source venv/bin/activate

That is it -- no build step is needed.

--------------------------------------------------------------------------------
5. CONFIGURATION
--------------------------------------------------------------------------------

All user-editable settings are near the top of the pipeline, in three modules:

  modules/module_02_user_dataset_settings.py
    - train_data_address: path to your training Excel file.
    - train_sheet_name: sheet name, or None if the file has one sheet.
    - external_dataset_address: path to an independent test file, or "NO".
    - test_portion: portion of training data held out for testing (e.g. "30%"),
      or 0 for training/cross-validation only.

  modules/module_03_output_configuration.py
    - results_folder_address: folder where the results Excel file is written.
      The file name is generated from the dataset name plus run date/time.

  modules/module_05_hyperparameter_configuration.py
    - The central configuration block: ANALYSIS_MODE (Supervised /
      Semi-Supervised), RANDOM_SEED, N_FOLDS, CV_SHUFFLE, NOF (number of
      features/components), FEATURE_SELECTION_METHOD, feature extraction
      choices, classifier list, and the hyperparameter search spaces.
      Change only the values you need; accepted values are documented beside
      each setting in the file.

Also note module_04_pipeline_control.py, where you choose the scenario
(1 = raw data only, 2 = + feature selection, 3 = + feature extraction,
4 = selection then extraction, 5 = extraction then selection).

--------------------------------------------------------------------------------
6. HOW TO RUN
--------------------------------------------------------------------------------

From the project root (the folder containing main.py), run:

  python main.py

main.py executes modules 01 through 25 sequentially, in order, inside one
shared namespace. This is exactly how the original single-file script ran, so
the behavior and results are identical. Watch the console for progress
messages; when the run finishes, open the Excel report written to your
configured results folder.

--------------------------------------------------------------------------------
7. PROJECT STRUCTURE
--------------------------------------------------------------------------------

Automated-ML-Classification-Workflow/
|
|-- main.py ....................................... entry point; runs modules
|                                                   01-25 in a shared namespace
|-- README.txt .................................... this file
|
|-- modules/
    |-- __init__.py .............................. marks "modules" as a package
    |-- module_01_drive_setup.py ................. Google Drive setup
    |-- module_02_user_dataset_settings.py ....... user dataset settings
    |-- module_03_output_configuration.py ........ output configuration
    |-- module_04_pipeline_control.py ............ pipeline control (scenario)
    |-- module_05_hyperparameter_configuration.py  hyperparameter configuration
    |-- module_06_imports_libraries.py ........... imports / libraries
    |-- module_07_data_preparation_setup.py ...... data preparation & train/test
    |                                             setup
    |-- module_08_excel_reporting_helpers.py ..... Excel reporting helpers
    |-- module_09_evaluation_autoencoder_helpers.py  evaluation & autoencoder
    |                                             helpers
    |-- module_10_feature_selection_methods.py ... feature selection methods
    |-- module_11_feature_extraction_methods.py .. feature extraction methods
    |-- module_12_method_registry_mapping.py ..... method registry mapping
    |-- module_13_classifier_configuration.py .... classifier configuration
    |-- module_14_active_feature_methods.py ...... active feature methods
    |-- module_15_dataset_loading_cleaning.py .... dataset loading & cleaning
    |-- module_16_train_test_preprocessing.py .... train/test preprocessing
    |-- module_17_dataset_preprocessing_reporting.py  dataset & preprocessing
    |                                             reporting
    |-- module_18_outcome_handling_cv_setup.py ... outcome handling & CV setup
    |-- module_19_feature_stage_execution.py ..... feature stage execution
    |-- module_20_hyperopt_classifier_setup.py ... hyperparameter optimization
    |                                             & classifier setup
    |-- module_21_kfold_training.py .............. k-fold training
    |-- module_22_model_evaluation_metrics.py .... model evaluation & metrics
    |-- module_23_results_aggregation_summary.py . results aggregation & summary
    |-- module_24_final_excel_reporting.py ....... final Excel reporting
    |-- module_25_pipeline_completion_checks.py .. pipeline completion checks

--------------------------------------------------------------------------------
8. OUTPUT FILES
--------------------------------------------------------------------------------

The pipeline writes one Excel workbook (.xlsx) into the folder configured in
module_03 (results_folder_address). The file name follows the format:

  <DatasetName>_YYYY-MM-DD_HH-MM-SS.xlsx

The workbook contains sheets for, among others:

  * Your input data summary.
  * Class distribution of the outcome variable.
  * The classifier configuration used.
  * Feature selection / extraction results per method.
  * Per-fold and averaged evaluation metrics (accuracy, precision, recall,
    F1, AUC, confusion matrix).

Refer to module_03_output_configuration.py to see exactly where the report is
written.

--------------------------------------------------------------------------------
9. IMPORTANT NOTES
--------------------------------------------------------------------------------

  * tips:
    - Always edit the settings modules (02, 03, 05) with a plain text editor
      and keep the surrounding quotes and commas intact.
    - Use raw strings for Windows paths, e.g. r"E:\data\train.xlsx", so
      backslashes are not interpreted as escape characters.
    - Start with scenario 1 and a small N_FOLDS value (e.g. 3) on a small
      dataset to confirm everything runs, then scale up.
    - The first run may take extra time because missing packages are
      auto-installed.
    - A random seed (RANDOM_SEED) is set for reproducibility, but some methods
      (like t-SNE) can still vary slightly between runs.

--------------------------------------------------------------------------------
10. LICENSE
--------------------------------------------------------------------------------

License: MIT License (c) 2026 Radiuma (radiuma.com). All rights reserved.


================================================================================
                              END OF README
================================================================================
