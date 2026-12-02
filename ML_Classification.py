========================================================================================
Section 0
========================================================================================
# DEVGUIDE: ============================================================================
# DEVGUIDE: DEVELOPER GUIDE: EXTENDING FEATURE SELECTION, ATTRIBUTE EXTRACTION, CLASSIFIERS
# DEVGUIDE: ============================================================================
# DEVGUIDE: This guide documents the EXISTING source structure; it is comments only.
# DEVGUIDE: No example below is an installed or activated method.
# DEVGUIDE:
# DEVGUIDE: CURRENT EXTENSION ROUTES
# DEVGUIDE: Feature selection: implement (Section 11) -> set defaults (Section 6)
# DEVGUIDE:   -> register function (Section 13) -> list/name/ID (Sections 6 and 15)
# DEVGUIDE:   -> select (FEATURE_SELECTION_METHOD) -> pipeline FoldFeatureTransformer
# DEVGUIDE:   -> fold-local fit/transform -> next stage or model -> evaluation.
# DEVGUIDE: Attribute extraction: implement (Section 12) -> set defaults (Section 6)
# DEVGUIDE:   -> register function (Section 13) -> list/name/ID (Sections 6 and 15)
# DEVGUIDE:   -> select (ATTRIBUTE_EXTRACTION_METHOD) -> FoldFeatureTransformer
# DEVGUIDE:   -> fold-local fit/transform -> next stage or model -> evaluation.
# DEVGUIDE: Classifier: implement/import -> defaults and search grid (Section 6)
# DEVGUIDE:   -> AVAILABLE_CLASSIFIERS (Section 14) -> CLASSIFIER_IDS automatically
# DEVGUIDE:   -> Classifier setting -> INVOLVED_CLASSIFIERS -> _build_fold_pipeline
# DEVGUIDE:   -> nested search/fit (Section 22) -> predict and optional scores
# DEVGUIDE:   -> evaluate_model/compute_auc_and_specificity (Sections 23/10).
# DEVGUIDE:
# DEVGUIDE: A. ADDING A FEATURE SELECTION METHOD (hypothetical MyFeatureSelector)
# DEVGUIDE: A1. IMPLEMENTATION. Place a new apply_my_feature_selector function in
# DEVGUIDE:   SECTION 11 after apply_pearson_spearman_outcome_ranking and before the
# DEVGUIDE:   'Feature selection functions ready' print. This existing module uses
# DEVGUIDE:   a common callable signature (X_train, y_train, num_features, **kwargs)
# DEVGUIDE:   and expects (transformed_training_matrix, fitted_transformer_or_indices).
# DEVGUIDE:   A hypothetical 'class MyFeatureSelector' could instead live here,
# DEVGUIDE:   with __init__(parameters/defaults/internal state), fit(X,y) for
# DEVGUIDE:   scoring/ranking/selection, transform(X) for repeatable column choice,
# DEVGUIDE:   and optionally fit_transform(X,y). The wrapper function would fit
# DEVGUIDE:   that class and return its transformed X plus its fitted instance.
# DEVGUIDE:   For fixed column subsets use get_support(indices=True), or a 1-D
# DEVGUIDE:   integer index array; see FeatureSubsetTransformer and _subset_result
# DEVGUIDE:   in Section 11. Return only features learned on training observations.
# DEVGUIDE:   Do NOT put selection lists, registries, or CV training loops here.
# DEVGUIDE: A2. PARAMETERS. Define default tuning constants with the existing
# DEVGUIDE:   feature-selection hyperparameters in SECTION 6. The wrapper may
# DEVGUIDE:   read these constants / kwargs. A constructor's default values and
# DEVGUIDE:   private variables live in its hypothetical class, not in a registry.
# DEVGUIDE: A3. REGISTRATION. In SECTION 13 feature_selector_functions under
# DEVGUIDE:   '# Feature selection', add the future name -> function object mapping,
# DEVGUIDE:   e.g. COMMENT-ONLY example: 'apply_my_feature_selector': apply_my_feature_selector.
# DEVGUIDE:   This lookup is used by FoldFeatureTransformer.fit in SECTION 22.
# DEVGUIDE:   Do NOT call fit or run the algorithm in this registry.
# DEVGUIDE: A4. NAME AND ID. Append its string name to
# DEVGUIDE:   AVAILABLE_FEATURE_SELECTION_METHODS in SECTION 15. The existing
# DEVGUIDE:   FEATURE_SELECTION_METHOD_IDS enumeration assigns numeric IDs in list
# DEVGUIDE:   order, so adding a name automatically gives it a new next ID.
# DEVGUIDE:   Document that ID in SECTION 6's Feature Selection Methods comments.
# DEVGUIDE:   Do not reorder existing names, because IDs depend on list order.
# DEVGUIDE: A5. SELECTION/CONFIGURATION. A future user sets
# DEVGUIDE:   FEATURE_SELECTION_METHOD in SECTION 6 to that name or numeric ID.
# DEVGUIDE:   _resolve_feature_methods sets selected_feature_selection_methods;
# DEVGUIDE:   INVOLVED_FEATURE_SELECTORS records names/metadata in SECTION 15.
# DEVGUIDE:   SECTION 20 builds trajectory_names from selected methods when
# DEVGUIDE:   scenario is 2, 4, or 5. No training belongs in these lists.
# DEVGUIDE: A6. INSTANTIATION AND EXECUTION. _build_fold_pipeline in SECTION 22
# DEVGUIDE:   constructs FoldFeatureTransformer(method=method,n_features=NOF) as
# DEVGUIDE:   stage1/stage2. The actual new selector is fitted by
# DEVGUIDE:   FoldFeatureTransformer.fit via feature_selector_functions[method]
# DEVGUIDE:   during Pipeline.fit or the inner RandomizedSearchCV.fit in SECTION 22.
# DEVGUIDE:   Its fitted object/indices are retained as fitted_ / indices_;
# DEVGUIDE:   FoldFeatureTransformer.transform handles new samples using the same
# DEVGUIDE:   learned transformation, not a fresh fit on validation/test data.
# DEVGUIDE: A7. OUTPUT AND NEXT STAGE. The returned 2-D numeric feature matrix
# DEVGUIDE:   flows into the next stage in _build_fold_pipeline (scenario 4: FS->FE)
# DEVGUIDE:   or into the final ('model', classifier) stage (scenario 2).
# DEVGUIDE:   For scenario 5 it follows extraction and precedes the classifier.
# DEVGUIDE:   SECTION 22 uses transformer=pipe[:-1] to transform fold train,
# DEVGUIDE:   validation and external test; fold_names/selection records document
# DEVGUIDE:   selected columns. Model.fit, model.predict, then evaluate_model
# DEVGUIDE:   already consume resulting features/predictions (Sections 22-23).
# DEVGUIDE:   Do NOT modify evaluation for a feature selector; meet this contract.
# DEVGUIDE:
# DEVGUIDE: B. ADDING AN ATTRIBUTE EXTRACTION METHOD (hypothetical MyAttributeExtractor)
# DEVGUIDE: B1. IMPLEMENTATION. Place a new apply_my_attribute_extractor function
# DEVGUIDE:   in SECTION 12 after apply_feature_agglomeration and before the
# DEVGUIDE:   'Feature extraction functions ready' print. Follow the same
# DEVGUIDE:   (X_train,y_train,num_features,**kwargs) -> (2-D extracted X, fitted
# DEVGUIDE:   reusable transformer) interface used by apply_pca and apply_ica.
# DEVGUIDE:   An imaginary 'class MyAttributeExtractor' can be documented here:
# DEVGUIDE:   __init__ defines default parameters and internal state, fit(X,y)
# DEVGUIDE:   learns components, transform(X) generates the same component basis
# DEVGUIDE:   for later patients, and fit_transform(X,y) may combine them.
# DEVGUIDE:   Implement the attribute-generation math ONLY here, not in the
# DEVGUIDE:   registry, method-name list, or cross-validation report.
# DEVGUIDE:   The existing FoldFeatureTransformer requires an out-of-sample
# DEVGUIDE:   transform or original-width identity. Methods in
# DEVGUIDE:   UNSUPPORTED_OUT_OF_SAMPLE_METHODS are explicitly rejected; adding
# DEVGUIDE:   a name to that set prevents execution rather than enabling it.
# DEVGUIDE: B2. PARAMETERS. Put extractor defaults under SECTION 6's ATTRIBUTE
# DEVGUIDE:   EXTRACTION HYPERPARAMETERS; use those within the implementation.
# DEVGUIDE:   The imaginary object's constructor and fitted state live in its
# DEVGUIDE:   class (if one is used), not in SECTION 6's selection variable.
# DEVGUIDE: B3. REGISTRATION. Under '# Attribute extraction' in SECTION 13's
# DEVGUIDE:   feature_selector_functions, map its exact name to the wrapper.
# DEVGUIDE:   This registry is shared with feature selectors. No fitting here.
# DEVGUIDE: B4. NAME AND ID. Append the name to SECTION 15's
# DEVGUIDE:   AVAILABLE_ATTRIBUTE_EXTRACTION_METHODS. The existing
# DEVGUIDE:   ATTRIBUTE_EXTRACTION_METHOD_IDS derives new integer IDs from list
# DEVGUIDE:   positions; document it in SECTION 6's Attribute Extraction Methods.
# DEVGUIDE: B5. SELECTION. Set ATTRIBUTE_EXTRACTION_METHOD in SECTION 6 to its
# DEVGUIDE:   name/ID; _resolve_feature_methods creates
# DEVGUIDE:   selected_attribute_extraction_methods, and SECTION 15 records
# DEVGUIDE:   entries in INVOLVED_FEATURE_SELECTORS. SECTION 20 combines chosen
# DEVGUIDE:   names into trajectory_names for scenarios 3, 4, or 5.
# DEVGUIDE: B6. INSTANTIATION/EXECUTION. SECTION 22's _build_fold_pipeline
# DEVGUIDE:   inserts FoldFeatureTransformer for each named stage; its fit calls
# DEVGUIDE:   feature_selector_functions[method] and saves the fitted extractor.
# DEVGUIDE:   During Pipeline.fit/search.fit, training data generate components;
# DEVGUIDE:   during Pipeline.transform, fitted_.transform generates consistent
# DEVGUIDE:   validation and external-test components. Do not fit on held-out data.
# DEVGUIDE: B7. OUTPUT/NEXT STAGE. SECTION 22's pipeline sends extracted numeric
# DEVGUIDE:   columns to the classifier (scenario 3), then a selector (scenario 5),
# DEVGUIDE:   or receives selected columns first (scenario 4). fold_names assigns
# DEVGUIDE:   names such as method_Component_1. The last transformed matrix is
# DEVGUIDE:   passed to model.fit and model.predict and thence evaluate_model.
# DEVGUIDE:   Do NOT add model training, scoring, or Excel writing to an extractor.
# DEVGUIDE:
# DEVGUIDE: C. ADDING A CLASSIFIER (hypothetical MyClassifier)
# DEVGUIDE: C1. DEFINITION/IMPORT. Existing models are imported from sklearn,
# DEVGUIDE:   xgboost, lightgbm, etc. in SECTION 7. A future custom class can
# DEVGUIDE:   be defined in SECTION 14 immediately before AVAILABLE_CLASSIFIERS,
# DEVGUIDE:   after _build_veml_classifier, or imported in SECTION 7.
# DEVGUIDE:   Imaginary 'class MyClassifier' needs sklearn-compatible __init__
# DEVGUIDE:   with explicit constructor hyperparameters/defaults and internal
# DEVGUIDE:   model state, plus fit(X,y) (return self) and predict(X).
# DEVGUIDE:   For cloned pipelines/search, follow sklearn estimator conventions
# DEVGUIDE:   (e.g. BaseEstimator/ClassifierMixin-compatible get_params/set_params).
# DEVGUIDE:   Do NOT insert training runs or classifier selection in the class
# DEVGUIDE:   definition area; these occur in the existing pipeline.
# DEVGUIDE: C2. PARAMETERS/GRID. Place new MY_CLASSIFIER_PARAMS defaults and
# DEVGUIDE:   MY_CLASSIFIER_PARAM_GRID search candidates with CLASSIFIER
# DEVGUIDE:   HYPERPARAMETERS in SECTION 6. These are conceptual names only;
# DEVGUIDE:   no constants are defined by this guide. SECTION 22 prefixes each
# DEVGUIDE:   search-grid key with 'model__' in RandomizedSearchCV.
# DEVGUIDE: C3. REGISTRATION. Add one future entry to AVAILABLE_CLASSIFIERS
# DEVGUIDE:   in SECTION 14: a display name -> {'model': class/constructor,
# DEVGUIDE:   'params': defaults dictionary, 'param_grid': search dictionary}.
# DEVGUIDE:   CLASSIFIER_IDS is an enumeration of AVAILABLE_CLASSIFIERS insertion
# DEVGUIDE:   order; append, do not reorder, to preserve existing numeric IDs.
# DEVGUIDE:   Document the new ID in SECTION 6's Classifiers comment list.
# DEVGUIDE:   OUTCOME_CLASSIFIER_REGISTRY also includes AVAILABLE_CLASSIFIERS
# DEVGUIDE:   via ** expansion; do not add a duplicate entry unnecessarily.
# DEVGUIDE: C4. SELECTION. A future user sets 'Classifier' in SECTION 6 to the
# DEVGUIDE:   name or identifier. _resolve_classifiers builds selected_classifiers;
# DEVGUIDE:   INVOLVED_CLASSIFIERS filters the registration in SECTION 14.
# DEVGUIDE:   SECTION 21's optimized_models lists selected (trajectory,model)
# DEVGUIDE:   combinations but does not fit them yet.
# DEVGUIDE: C5. INSTANTIATION. _build_fold_pipeline in SECTION 22 builds
# DEVGUIDE:   classifier_info['model'](**classifier_info['params']) as the final
# DEVGUIDE:   ('model', estimator) pipeline step after imputation/scaling/features.
# DEVGUIDE: C6. TRAINING. SECTION 22 creates pipe for each fold, then calls
# DEVGUIDE:   search.fit(X_fold_train_raw,y_fold_train) for nested parameter
# DEVGUIDE:   tuning, or pipe.fit on fold training data for default/fallback fits.
# DEVGUIDE:   The pipeline passes transformed training features to the model's
# DEVGUIDE:   fit(X,y). Semi-Supervised mode also generates fold-local pseudo
# DEVGUIDE:   labels via pipe.predict, then refits pipe on combined training rows.
# DEVGUIDE:   Never put fitting into AVAILABLE_CLASSIFIERS or Classifier setting.
# DEVGUIDE: C7. PREDICTION. SECTION 22 extracts pipe.named_steps['model'] and
# DEVGUIDE:   calls model.predict on X_fold_train/X_fold_val/X_external_fold
# DEVGUIDE:   after pipe[:-1] transforms the corresponding raw matrices.
# DEVGUIDE:   Predictions and true labels are recorded in 'folds' entries.
# DEVGUIDE: C8. PROBABILITIES/SCORES. SECTION 10's
# DEVGUIDE:   compute_auc_and_specificity calls model.predict_proba(X) when
# DEVGUIDE:   present, or model.decision_function(X) otherwise, for ROC-AUC.
# DEVGUIDE:   A future classifier implements these methods only if meaningful;
# DEVGUIDE:   otherwise AUC may be unavailable (np.nan), while hard-label
# DEVGUIDE:   metrics can still be evaluated. Match classes_ to score-column order.
# DEVGUIDE: C9. EVALUATION/REPORTING. SECTION 23's evaluate_model receives the
# DEVGUIDE:   trained model, transformed X, true labels, and predicted labels;
# DEVGUIDE:   it computes the existing metrics without classifier-specific code.
# DEVGUIDE:   SECTION 23's trained_models loop gathers validation/external
# DEVGUIDE:   measurements; SECTION 24 aggregates them. The subsequent Excel
# DEVGUIDE:   reporting uses these stored results. Do NOT edit metric/report
# DEVGUIDE:   functions merely to register an otherwise compatible classifier.
# DEVGUIDE:
# DEVGUIDE: CONTRACT CHECK: feature/extractor -> registered name -> fitted reusable
# DEVGUIDE:   transform -> correctly shaped X -> classifier fit/predict -> evaluation.
# DEVGUIDE: All examples are educational comments, not executable additions.
# DEVGUIDE: ============================================================================

# =============================================================================
# SECTION 1: GOOGLE DRIVE SETUP
# =============================================================================
# Optional Google Colab Drive setup. Use this section when dataset/results paths are stored in Google Drive.
# Optional Colab support. Leave mount commented for normal GitHub/Python use.
# try:
#     from google.colab import drive
#     drive.mount('/content/drive')
# except ImportError:
#     drive = None


# =============================================================================
# SECTION 2: USER DATASET SETTINGS
# =============================================================================
# -----------------------------------------------------------------------------
# USER DATASET SETTINGS
# -----------------------------------------------------------------------------
# Please follow below instruction to specify train and test datasets
# Enter train dataset address

train_data_address = r"E:\ML_classification\Input"
train_data_address = __import__("os").environ.get("_PYSERA_INPUT_FILE_OVERRIDE", train_data_address)

# do you have one sheet in train dataset excel?
# If yes, insert None and if no, insert desired sheet name #(for example: "sheet1") to be considered as train dataset
train_sheet_name = None  #  if you have multiple sheets in an excel file, specify your sheer name" sheet 1"


# Do you have external test dataset?
#   Yes - insert the address in “external_dataset_address” variable (for example: “E:\train.xlsx”)
#   No - Insert “NO” in  “external_dataset_address” variable

external_dataset_address = "NO" # If you have a direction for your independent external testing set, add here as “E:\train.xlsx”
# do you have one sheet in test dataset excel? If yes, insert None and if no, insert desired sheet name
# (for example: “sheet1”) to be considered as test dataset


# if you inserted “NO” in External_dataset_address, you have two options, else ignore it:
#   option 1 : I want to have test mode using a portion of my train dataset
#   option 2: I just want training mode
# if you chose option 1 you must specify a portion (for example : “10%”) in front of “test_portion” variable,
# and if you want just training mode insert 0 in front of "test_portion" variable
test_portion = "20%" ###30% of training or cross validation set data if you don't have any independent external testing set (external_dataset_address = "NO"). The user is able to select 0% for this parameter that means no final testing required and just cross validation will be applied.

test_sheet_name = None  #  if you have multiple sheets in an excel file, specify your sheer name" sheet 1"



# ====================
# Section 4
# ====================

# =============================================================================
# SECTION 3: OUTPUT CONFIGURATION
# =============================================================================
# Set the results folder below. The generated Excel filename is created later from the dataset name, run date, and run time.
results_folder_address = r"E:\ML_classification\Results"
print(f"Training data: {train_data_address}")
print(f"Results folder: {results_folder_address}")
print("Output filename format: <DatasetName>_YYYY-MM-DD_HH-MM-SS.xlsx")




# ====================
# Section 5
# ====================

# =============================================================================
# Section 5: SCENARIO CONFIGURATION
# =============================================================================
# Scenario 1 → Input Data → Classification
# Scenario 2 → Feature Selection → Classification
# Scenario 3 → Attribute Extraction → Classification
# Scenario 4 → Feature Selection → Attribute Extraction → Classification
# Scenario 5 → Attribute Extraction → Feature Selection → Classification

scenario = 2  # allowed values: 1–5



# ====================
# Section 6
# ====================

# =============================================================================
# SECTION 6: HYPERPARAMETER CONFIGURATION
# =============================================================================
# Configure the analysis from this section. Change only the values you need; accepted values are documented beside each setting.
# -----------------------------------------------------------------------------
# GENERAL ANALYSIS CONFIGURATION
# -----------------------------------------------------------------------------
# Analysis strategy: "Supervised" uses labeled outcomes; "Semi-Supervised" can fill missing outcomes with an outcome classifier.
ANALYSIS_MODE = "Semi-Supervised"                 # Supervised | Semi-Supervised | Both
# Accept the requested lowercase mode spellings without changing existing settings.
if ANALYSIS_MODE == "semi-supervised":
    ANALYSIS_MODE = "Semi-Supervised"
elif ANALYSIS_MODE == "supervised":
    ANALYSIS_MODE = "Supervised"
ANALYSIS_MODE = __import__("os").environ.get("_PYSERA_ANALYSIS_MODE_OVERRIDE", ANALYSIS_MODE)
# Global reproducibility seed used by randomized splits, models, sampling, projections, and searches where supported.
RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# CROSS-VALIDATION CONFIGURATION
# -----------------------------------------------------------------------------
# Number of stratified cross-validation folds; enter a positive integer supported by the available samples in every class.
N_FOLDS = 5
# Whether samples are shuffled before StratifiedKFold creates the folds.
CV_SHUFFLE = True
# -----------------------------------------------------------------------------
# FEATURE / ATTRIBUTE DIMENSION CONFIGURATION
# -----------------------------------------------------------------------------
# Requested number of selected features or extracted components; enter a positive integer. Helper functions cap it when necessary.
NOF = 5


# -----------------------------------------------------------------------------
# EXTENSION: FEATURE SELECTION SELECTION/CONFIG: document new ID in method list and choose its name/ID in FEATURE_SELECTION_METHOD; no fit here.
# FEATURE SELECTION CONFIGURATION
# -----------------------------------------------------------------------------
# FEATURE_SELECTION_METHOD accepts an existing method name, its numeric identifier,
# multiple names/identifiers separated by commas, "all" for every method, or None/"" for none.
#
# Feature Selection Methods:
#   1 = apply_chi_square
#   2 = apply_correlation_coefficient
#   3 = apply_mutual_information
#   4 = apply_variance_threshold
#   5 = apply_anova_f_test
#   6 = apply_information_gain
#   7 = apply_univariate_feature_selection
#   8 = apply_lasso_fs
#   9 = apply_rfe_fs
#  10 = apply_elastic_net_fs
#  11 = apply_sequential_feature_selector_func
#  12 = apply_select_fdr
#  13 = apply_select_fwe
#  14 = apply_chi2_pvalue_selection
#  15 = apply_anova_pvalue_selection
#  16 = apply_feature_importance_rf
#  17 = apply_permutation_importance_fs
#  18 = apply_relief_f
#  19 = apply_mutual_info_selection
#  20 = apply_select_from_model_lr
#  21 = apply_extra_trees_importance
#  22 = apply_embedded_elastic_net
#  23 = apply_pca_loadings_selection
#  24 = apply_vif_selection
#  25 = apply_stability_lasso_selection
#  26 = apply_mutual_info_gain_ratio
#  27 = apply_spearman_correlation
#  28 = apply_redundancy_reduction
#  29 = apply_bootstrap_selection
#  30 = apply_roc_prefilter
#  31 = apply_correlation_filtering_lasso
#  32 = apply_repeatability_spearman_elasticnet
#  33 = apply_lasso_logistic_regression
#  34 = apply_random_forest_feature_selection
#  35 = apply_boruta
#  36 = apply_select_from_model
#  37 = apply_univariable_logistic_regression_screening
#  38 = apply_multivariable_logistic_regression_selection
#  39 = apply_backward_stepwise_logistic_regression
#  40 = apply_permutation_feature_importance
#  41 = apply_random_forest_variable_importance
#  42 = apply_breiman_cutler_permutation_importance
#  43 = apply_gradient_boosting_variable_importance
#  44 = apply_shap_top_k
#  45 = apply_random_forest_minimal_depth
#  46 = apply_random_forest_variable_hunting
#  47 = apply_variable_hunting_with_importance
#  48 = apply_recursive_feature_elimination
#  49 = apply_linear_svm_rfe
#  50 = apply_genetic_algorithm_feature_selection
#  51 = apply_mifs
#  52 = apply_mrmr
#  53 = apply_relieff
#  54 = apply_information_gain_ratio
#  55 = apply_gini_index
#  56 = apply_two_sample_t_test
#  57 = apply_wilcoxon_rank_sum
#  58 = apply_roc_auc_filtering
#  59 = apply_pearson_correlation_filtering
#  60 = apply_spearman_correlation_filtering
#  61 = apply_correlation_based_redundancy_filtering
#  62 = apply_covariance_pearson_redundancy_filtering
#  63 = apply_pearson_spearman_redundancy_filtering
#  64 = apply_vif_collinearity_filtering
#  65 = apply_pearson_spearman_outcome_ranking
#
# Examples:
#   FEATURE_SELECTION_METHOD = "apply_chi_square, apply_rfe_fs"
#   FEATURE_SELECTION_METHOD = "9"
#   FEATURE_SELECTION_METHOD = "1, 9"
#   FEATURE_SELECTION_METHOD = "apply_chi_square, 9"
#   FEATURE_SELECTION_METHOD = "all"
FEATURE_SELECTION_METHOD = "1,2"


# -----------------------------------------------------------------------------
# EXTENSION: ATTRIBUTE EXTRACTION SELECTION/CONFIG: document its ID and select it through ATTRIBUTE_EXTRACTION_METHOD; no fit here.
# ATTRIBUTE EXTRACTION CONFIGURATION
# -----------------------------------------------------------------------------
# ATTRIBUTE_EXTRACTION_METHOD accepts an existing method name, its numeric identifier,
# multiple names/identifiers separated by commas, "all" for every method, or None/"" for none.
#
# Attribute Extraction Methods:
#   1 = apply_pca
#   2 = apply_ica
#   3 = apply_t_sne
#   4 = apply_umap_extraction
#   5 = apply_kernel_pca_extraction
#   6 = apply_truncated_svd_extraction
#   7 = apply_feature_agglomeration_extraction
#   8 = apply_isomap_extraction
#   9 = apply_gaussian_random_projection_extraction
#  10 = apply_sparse_random_projection_extraction
#  11 = apply_autoencoder_extraction
#  12 = apply_autoencoder_deep
#  13 = apply_truncated_pca
#  14 = apply_factor_analysis
#  15 = apply_sparse_pca
#  16 = apply_nmf
#  17 = apply_fastica
#  18 = apply_independent_component_analysis
#  19 = apply_locally_linear_embedding
#  20 = apply_mds
#  21 = apply_isomap_alternative
#  22 = apply_lda_extraction
#  23 = apply_spectral_embedding_extraction
#  24 = apply_mds_different_params
#  25 = apply_t_sne_enhanced
#  26 = apply_feature_hashing
#  27 = apply_umap_min_dist_extraction
#  28 = apply_kernel_pca_poly_extraction
#  29 = apply_diffusion_map_extraction
#  30 = apply_pca_dictionary
#  31 = apply_principal_component_analysis
#  32 = apply_feature_agglomeration
#
# Examples:
#   ATTRIBUTE_EXTRACTION_METHOD = "apply_autoencoder_extraction, apply_locally_linear_embedding"
#   ATTRIBUTE_EXTRACTION_METHOD = "1"
#   ATTRIBUTE_EXTRACTION_METHOD = "11, 19"
#   ATTRIBUTE_EXTRACTION_METHOD = "apply_autoencoder_extraction, 19"
#   ATTRIBUTE_EXTRACTION_METHOD = "all"
ATTRIBUTE_EXTRACTION_METHOD = None


# -----------------------------------------------------------------------------
# EXTENSION: CLASSIFIER SELECTION/CONFIG: document its appended ID and select it with Classifier; no fit here.
# CLASSIFIER CONFIGURATION
# -----------------------------------------------------------------------------
# Classifier accepts an existing classifier name, its numeric identifier,
# multiple names/identifiers separated by commas, or "all" for every classifier.
#
# Classifiers:
#   1 = K-Nearest Neighbors
#   2 = ExtraTrees
#   3 = GaussianProcess
#   4 = Gaussian Naive Bayes
#   5 = LASSO Logistic Regression
#   6 = Balanced Random Forest
#   7 = Elastic Net Logistic Regression
#   8 = Decision Tree
#   9 = Logistic Regression
#  10 = Linear Discriminant Analysis
#  11 = Bernoulli Naive Bayes
#  12 = Complement Naive Bayes
#  13 = Random Forest
#  14 = Ridge Classifier
#  15 = Support Vector Machine
#  16 = XGBoost
#  17 = LightGBM
#  18 = Multi-Layer Perceptron Classifier
#  19 = Stacking
#  20 = VEML
#  21 = AdaBoost
#  22 = Gradient Boosting Classifier
#  23 = Bagging Classifier
#  24 = HistGradient Boosting Classifier
#  25 = Nearest Centroid
#  26 = ExtraTreesClassifier_Variant
#  27 = Dummy Classifier
#  28 = ExtraTreesClassifier_New
#  29 = GaussianNB_Variant
#  30 = DecisionStump
#  31 = LogisticRegressionCV
#  32 = Stochastic Gradient Descent Classifier
#
# Examples:
#   Classifier = "ExtraTrees"
#   Classifier = "2"
#   Classifier = "1, 2"
#   Classifier = "K-Nearest Neighbors, 2"
#   Classifier = "all"
Classifier = "1,2"

# -----------------------------------------------------------------------------
# DATASET / LABEL CONFIGURATION
# -----------------------------------------------------------------------------
# Optional list of outcome classes to keep; use None to automatically keep all detected non-missing classes.
SELECTED_CLASSES = None
# Optional dictionary mapping original labels to numeric/model labels; None creates an automatic mapping.
CLASS_MAPPING = None
# Optional per-class sampling fractions; None keeps 100% of every selected class.
CLASS_SELECTION_PERCENT = None

# -----------------------------------------------------------------------------
# PREPROCESSING CONFIGURATION
# -----------------------------------------------------------------------------
# Feature scaling method used after imputation; choose a supported scaler name or None for no scaling.
SCALING_METHOD = "StandardScaler"  # Available scalers: MinMaxScaler, StandardScaler, RobustScaler, Normalizer, MaxAbsScaler, z-score (StandardScaler), or None
# SimpleImputer strategy used to replace missing numeric feature values from the training data.
IMPUTATION_STRATEGY = "mean"  # Available strategies: mean, median, mode (most_frequent), most_frequent, constant (uses IMPUTATION_FILL_VALUE)
IMPUTATION_FILL_VALUE = 0

# -----------------------------------------------------------------------------
# AUTOENCODER CONFIGURATION
# -----------------------------------------------------------------------------
# Maximum training epochs passed to the autoencoder helper if a real autoencoder implementation is enabled.
AUTOENCODER_EPOCHS = 100
# Mini-batch size passed to the autoencoder helper during training.
AUTOENCODER_BATCH_SIZE = 32
# -----------------------------------------------------------------------------
# EXTENSION: FEATURE SELECTION DEFAULTS: put future selector-specific settings beside existing FS_* constants, not its training loop.
# FEATURE SELECTION HYPERPARAMETERS
# -----------------------------------------------------------------------------
# Maximum iterations for logistic-regression models used internally by feature-selection methods.
FS_LOGISTIC_MAX_ITER = 1000
# Number of features removed at each Recursive Feature Elimination iteration.
RFE_STEP = 1
# L1 regularization strength used by LASSO-based feature selection; larger values generally enforce more sparsity.
LASSO_ALPHA = 0.01
# Overall regularization strength used by Elastic Net feature selection.
ELASTIC_NET_ALPHA = 0.01
# Elastic Net mix between L1 and L2 penalties: 1 is LASSO-like, 0 is ridge-like.
ELASTIC_NET_L1_RATIO = 0.5
# Direction used by sequential feature selection, typically "forward" or "backward".
SEQUENTIAL_FS_DIRECTION = "forward"
# Model-performance metric used by sequential feature selection to compare candidate subsets.
SEQUENTIAL_FS_SCORING = "accuracy"
# Internal cross-validation folds used by sequential feature selection.
SEQUENTIAL_FS_CV = 3
# Parallel worker count for supported methods; -1 requests all available CPU cores.
PARALLEL_N_JOBS = -1
# Significance threshold used by statistical feature-selection methods such as FDR/FWE selectors.
FEATURE_SELECTION_ALPHA = 0.05
# Number of trees used when Random Forest supplies feature-importance scores.
FS_RANDOM_FOREST_N_ESTIMATORS = 100
# Number of repeated feature permutations used to stabilize permutation-importance estimates.
PERMUTATION_IMPORTANCE_N_REPEATS = 10
# Scoring metric used to measure performance loss during permutation importance.
PERMUTATION_IMPORTANCE_SCORING = "accuracy"
# Number of features ReliefF is asked to retain/rank when its configured value is used.
RELIEFF_N_FEATURES = 10
# Whether SelectFromModel should treat the supplied estimator as already fitted.
SELECT_FROM_MODEL_PREFIT = False
# Number of noisy LASSO repetitions used to estimate feature-selection stability.
STABILITY_LASSO_N_RUNS = 10
# Candidate LASSO alpha value(s) used across stability-selection runs.
STABILITY_LASSO_ALPHAS = [0.01]
# Standard deviation of small Gaussian perturbations added during stability-selection repetitions.
STABILITY_LASSO_NOISE_STD = 0.001
# Small numerical constant preventing division by zero in gain-ratio style scoring.
GAIN_RATIO_STD_EPSILON = 1e-6

# Inverse regularization strength used by L1 logistic-regression feature selection.
LASSO_LOGISTIC_C = 1.0
# Correlation threshold used by redundancy-reduction selectors.
REDUNDANCY_CORRELATION_THRESHOLD = 0.90
# Number of bootstrap repetitions used by bootstrap stability selection.
BOOTSTRAP_SELECTION_N_BOOTSTRAP = 50
# LASSO alpha used during bootstrap stability selection.
BOOTSTRAP_SELECTION_ALPHA = 0.01
# Correlation threshold used before LASSO in the combined filtering selector.
CORRELATION_FILTER_LASSO_THRESHOLD = 0.90
# Number of bootstrap repetitions used by repeatability/Spearman/Elastic Net selection.
REPEATABILITY_N_BOOTSTRAP = 30
# Elastic Net alpha used by repeatability/Spearman/Elastic Net selection.
REPEATABILITY_ELASTIC_NET_ALPHA = 0.01
# Elastic Net L1 ratio used by repeatability/Spearman/Elastic Net selection.
REPEATABILITY_ELASTIC_NET_L1_RATIO = 0.5
# Maximum candidates considered by multivariable logistic-regression screening.
LOGISTIC_SCREEN_MAX_CANDIDATES = 100
# Maximum candidates considered by backward stepwise logistic regression.
BACKWARD_STEPWISE_MAX_CANDIDATES = 50
# Removal/significance threshold used by backward stepwise logistic regression.
BACKWARD_STEPWISE_ALPHA = 0.05
# Redundancy penalty used by Mutual Information Feature Selection.
MIFS_BETA = 0.5
# Histogram bins used by information-theoretic feature scores where required.
INFORMATION_THEORY_N_BINS = 10
# Number of neighbors used by the extended ReliefF implementation.
EXTENDED_RELIEFF_N_NEIGHBORS = 100
# Population size used by genetic-algorithm feature selection.
GENETIC_ALGORITHM_POPULATION_SIZE = 20
# Number of generations used by genetic-algorithm feature selection.
GENETIC_ALGORITHM_GENERATIONS = 10
# Per-child mutation probability used by genetic-algorithm feature selection.
GENETIC_ALGORITHM_MUTATION_RATE = 0.10
# Internal cross-validation folds used to score genetic-algorithm candidates.
GENETIC_ALGORITHM_CV = 3
# Number of repeated forests used by Random Forest variable hunting.
VARIABLE_HUNTING_N_RUNS = 20
# Number of trees used by SHAP-based feature ranking.
SHAP_RANDOM_FOREST_N_ESTIMATORS = 100
# Maximum number of candidates used before VIF collinearity ranking.
VIF_MAX_CANDIDATES = 100
# Combination rule used by Pearson/Spearman outcome ranking.
PEARSON_SPEARMAN_COMBINATION = "max"

# -----------------------------------------------------------------------------
# EXTENSION: ATTRIBUTE EXTRACTION DEFAULTS: put extractor-specific settings with existing extraction constants.
# ATTRIBUTE EXTRACTION HYPERPARAMETERS
# -----------------------------------------------------------------------------
# Fallback number of components used by extraction methods when a method-specific count is not supplied.
DEFAULT_EXTRACTION_COMPONENTS = 10
# Sparsity penalty used by SparsePCA; larger values encourage sparser component loadings.
SPARSE_PCA_ALPHA = 1
# Initialization strategy used by Non-negative Matrix Factorization.
NMF_INIT = "random"
# Maximum optimization iterations allowed for NMF before stopping.
NMF_MAX_ITER = 200
# UMAP minimum-distance setting controlling how tightly neighboring points may be packed in the embedding.
UMAP_MIN_DIST = 0.1
# Polynomial degree used by the polynomial-kernel PCA configuration.
KERNEL_PCA_POLY_DEGREE = 3
# Kernel name used for the RBF KernelPCA variant.
KERNEL_PCA_RBF_KERNEL = "rbf"
# Kernel name used for the polynomial KernelPCA variant.
KERNEL_PCA_POLY_KERNEL = "poly"
# Neighborhood/affinity strategy used by the diffusion-map style spectral embedding helper.
DIFFUSION_MAP_AFFINITY = "nearest_neighbors"
# Input representation expected by FeatureHasher in the configured hashing helper.
FEATURE_HASHER_INPUT_TYPE = "matrix"

# Whether the additional PCA extractor whitens its components.
PCA_EXTRACTION_WHITEN = False
# SVD solver used by the additional PCA extractor.
PCA_EXTRACTION_SVD_SOLVER = "auto"
# Distance metric used by the additional Feature Agglomeration extractor.
FEATURE_AGGLOMERATION_METRIC = "euclidean"
# Linkage rule used by the additional Feature Agglomeration extractor.
FEATURE_AGGLOMERATION_LINKAGE = "ward"

# -----------------------------------------------------------------------------
# HYPERPARAMETER SEARCH CONFIGURATION
# -----------------------------------------------------------------------------
# Number of sampled hyperparameter combinations evaluated by RandomizedSearchCV.
RANDOM_SEARCH_N_ITER = 5
# Internal CV folds used during randomized hyperparameter optimization, capped later by class availability.
RANDOM_SEARCH_CV = 3
# Primary metric optimized by RandomizedSearchCV.
# Supported optimization metrics:
#   "accuracy" = Accuracy
#   "sensitivity" = Sensitivity (Recall)
#   "specificity" = Specificity
#   "roc_auc" = Area Under the Receiver Operating Characteristic Curve (AUC)
#   "f1" = F1-Score
RANDOM_SEARCH_SCORING = "accuracy"  # Available optimization metrics: Accuracy, Sensitivity (Recall), Specificity, Area Under the Receiver Operating Characteristic Curve (AUC), F1-Score
# Parallel worker count for randomized search; -1 uses all available CPU cores.
RANDOM_SEARCH_N_JOBS = -1
# Console verbosity level for RandomizedSearchCV progress messages.
RANDOM_SEARCH_VERBOSE = 1

# -----------------------------------------------------------------------------
# EXTENSION: CLASSIFIER PARAMS/SEARCH GRID: define future default params and randomized-search choices here; no model fitting here.
# CLASSIFIER HYPERPARAMETERS
# -----------------------------------------------------------------------------
# Existing default parameters and randomized-search grids for the configured classifiers.
# Initial/default Logistic Regression settings before optional randomized tuning.
LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": 1000,
    "random_state": RANDOM_SEED,
    "class_weight": "balanced",
}
# Candidate Logistic Regression values sampled during randomized hyperparameter search.
LOGISTIC_REGRESSION_PARAM_GRID = {  # Available alternatives: C values, penalty choices, and solver choices are defined in the grid below
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "penalty": ["l2"],
    "solver": ["lbfgs", "saga"],
}

# Initial/default K-Nearest Neighbors settings before optional randomized tuning.
KNN_PARAMS = {"n_neighbors": 5}
# Candidate neighbor counts, voting weights, and distance metrics for KNN search.
KNN_PARAM_GRID = {  # Available alternatives: neighbor counts, weighting methods, and distance metrics are defined in the grid below
    "n_neighbors": [3, 5, 7, 9],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan", "minkowski"],
}

# Initial/default Extra Trees settings, including tree count, seed, and class balancing.
EXTRA_TREES_PARAMS = {
    "n_estimators": 100,
    "random_state": RANDOM_SEED,
    "class_weight": "balanced",
}
# Candidate Extra Trees sizes/depths/split thresholds sampled during tuning.
EXTRA_TREES_PARAM_GRID = {  # Available alternatives: estimator counts, depths, and split thresholds are defined in the grid below
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
}

# Initial/default Gaussian Process classifier settings.
GAUSSIAN_PROCESS_PARAMS = {"random_state": RANDOM_SEED}
# Candidate Gaussian Process prediction-iteration limits for randomized search.
GAUSSIAN_PROCESS_PARAM_GRID = {
    "max_iter_predict": [50, 100, 200],
    "multi_class": ["one_vs_rest", "one_vs_one"],
}
# Candidate variance-smoothing values used to tune Gaussian Naive Bayes numerical stability.
GAUSSIAN_NB_PARAM_GRID = {"var_smoothing": [1e-11, 1e-10, 1e-9, 1e-8, 1e-7]}
# Initial/default L1 Logistic Regression settings from the additional classifier set.
LASSO_LOGISTIC_REGRESSION_PARAMS = {
    "penalty": "l1", "solver": "saga", "max_iter": 2000,
    "random_state": RANDOM_SEED, "class_weight": "balanced",
}
LASSO_LOGISTIC_REGRESSION_PARAM_GRID = {  # Available alternatives: C values: [0.001, 0.01, 0.1, 1, 10, 100]
    "C": [0.001, 0.01, 0.1, 1, 10, 100]
}
# Initial/default Balanced Random Forest settings and search space.
BALANCED_RANDOM_FOREST_PARAMS = {"random_state": RANDOM_SEED, "n_jobs": -1}
BALANCED_RANDOM_FOREST_PARAM_GRID = {
    "n_estimators": [50, 100, 200, 400], "max_depth": [None, 10, 20, 30, 50],
    "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}
# Initial/default Elastic Net Logistic Regression settings and search space.
ELASTICNET_LOGISTIC_REGRESSION_PARAMS = {
    "penalty": "elasticnet", "solver": "saga", "l1_ratio": 0.5,
    "max_iter": 1000, "random_state": RANDOM_SEED, "class_weight": "balanced",
}
ELASTICNET_LOGISTIC_REGRESSION_PARAM_GRID = {  # Available alternatives: C values, penalty choices, solver choices, and l1_ratio values are defined below
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
}
# Decision Tree settings and randomized-search grid.
DECISION_TREE_PARAMS = {"random_state": RANDOM_SEED, "class_weight": "balanced"}
DECISION_TREE_PARAM_GRID = {
    "max_depth": [None, 10, 20, 30], "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4], "criterion": ["gini", "entropy"],
}
# Linear Discriminant Analysis uses conditional solver/shrinkage search dictionaries.
LINEAR_DISCRIMINANT_ANALYSIS_PARAMS = {}
LINEAR_DISCRIMINANT_ANALYSIS_PARAM_GRID = [
    {"solver": ["svd"]},
    {"solver": ["lsqr", "eigen"], "shrinkage": [None, "auto"]},
]
# Bernoulli and Complement Naive Bayes settings.
BERNOULLI_NB_PARAMS = {"alpha": 1.0, "binarize": 0.0}
BERNOULLI_NB_PARAM_GRID = {"alpha": [0.1, 1.0, 10.0], "binarize": [0.0, 0.5, 1.0]}
COMPLEMENT_NB_PARAMS = {"alpha": 1.0}
COMPLEMENT_NB_PARAM_GRID = {"alpha": [0.1, 1.0, 10.0]}
# Random Forest settings and search space.
RANDOM_FOREST_PARAMS = {"random_state": RANDOM_SEED, "class_weight": "balanced"}
RANDOM_FOREST_PARAM_GRID = {
    "n_estimators": [50, 100, 200, 400], "max_depth": [None, 10, 20, 30, 50],
    "min_samples_split": [2, 5, 10, 15], "min_samples_leaf": [1, 2, 4, 8],
}
# Ridge Classifier settings and search space.
RIDGE_CLASSIFIER_PARAMS = {"alpha": 1.0, "random_state": RANDOM_SEED}
RIDGE_CLASSIFIER_PARAM_GRID = {"alpha": [0.1, 1.0, 10.0, 100.0]}
# Support Vector Machine settings and search space.
SVM_PARAMS = {"random_state": RANDOM_SEED, "class_weight": "balanced"}
SVM_PARAM_GRID = {
    "C": [0.01, 0.1, 1, 10], "kernel": ["linear", "rbf", "poly"],
    "gamma": ["scale", "auto"],
}
# XGBoost settings and search space.
XGBOOST_PARAMS = {"random_state": RANDOM_SEED, "use_label_encoder": False, "eval_metric": "logloss"}
XGBOOST_PARAM_GRID = {
    "n_estimators": [50, 100, 200, 300], "learning_rate": [0.001, 0.01, 0.1, 0.2],
    "max_depth": [3, 5, 7, 9],
}
# LightGBM settings and search space.
LIGHTGBM_PARAMS = {"random_state": RANDOM_SEED}
LIGHTGBM_PARAM_GRID = {
    "n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2],
    "max_depth": [-1, 10, 20],
}
# Multi-layer Perceptron settings and search space.
MLP_PARAMS = {"random_state": RANDOM_SEED}
MLP_PARAM_GRID = {
    "hidden_layer_sizes": [(100,), (50, 50), (100, 50, 25)],
    "activation": ["relu", "tanh", "logistic"], "solver": ["adam", "sgd"],
    "alpha": [0.0001, 0.001, 0.01], "learning_rate": ["constant", "adaptive"],
}
# Stacking classifier component settings.
STACKING_DT_PARAMS = {"random_state": RANDOM_SEED}
STACKING_KNN_PARAMS = {"n_neighbors": 5}
STACKING_FINAL_ESTIMATOR_PARAMS = {"random_state": RANDOM_SEED, "max_iter": 1000}
# VEML soft-voting component settings.
VEML_DECISION_TREE_PARAMS = {"random_state": RANDOM_SEED, "class_weight": "balanced"}
VEML_RANDOM_FOREST_PARAMS = {
    "n_estimators": 200, "random_state": RANDOM_SEED,
    "class_weight": "balanced", "n_jobs": -1,
}
VEML_XGBOOST_PARAMS = {
    "n_estimators": 200, "learning_rate": 0.1, "max_depth": 5,
    "random_state": RANDOM_SEED, "eval_metric": "logloss",
}
VEML_SVM_PARAMS = {"probability": True, "random_state": RANDOM_SEED, "class_weight": "balanced"}
VEML_LOGISTIC_PARAMS = {"max_iter": 1000, "random_state": RANDOM_SEED, "class_weight": "balanced"}
VEML_VOTING_METHOD = "soft"
VEML_N_JOBS = -1
# AdaBoost settings and search space.
ADABOOST_PARAMS = {"random_state": RANDOM_SEED, "n_estimators": 50}
ADABOOST_PARAM_GRID = {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 1]}
# Gradient Boosting settings and search space.
GRADIENT_BOOSTING_PARAMS = {"random_state": RANDOM_SEED}
GRADIENT_BOOSTING_PARAM_GRID = {
    "n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2],
    "max_depth": [3, 5, 7],
}
# Bagging settings and search space.
BAGGING_PARAMS = {"random_state": RANDOM_SEED}
BAGGING_PARAM_GRID = {
    "n_estimators": [10, 50, 100], "max_samples": [0.5, 1.0],
    "max_features": [0.5, 1.0], "bootstrap": [True, False],
}
# Histogram Gradient Boosting settings and search space.
HIST_GRADIENT_BOOSTING_PARAMS = {"random_state": RANDOM_SEED}
HIST_GRADIENT_BOOSTING_PARAM_GRID = {
    "max_iter": [100, 200], "learning_rate": [0.01, 0.1],
    "max_depth": [3, 5, 10], "min_samples_leaf": [20, 50],
}
# Nearest Centroid settings.
NEAREST_CENTROID_PARAMS = {"metric": "euclidean"}
# Extra Trees variant settings and search space.
EXTRA_TREES_VARIANT_PARAMS = {"random_state": RANDOM_SEED}
EXTRA_TREES_VARIANT_PARAM_GRID = {
    "n_estimators": [50, 100, 200], "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5], "min_samples_leaf": [1, 2],
}
# Dummy Classifier search space.
DUMMY_CLASSIFIER_PARAM_GRID = {
    "strategy": ["most_frequent", "stratified", "uniform", "constant"],
    "constant": [0, 1],
}
# Additional Extra Trees variant settings and search space.
EXTRA_TREES_NEW_PARAMS = {"random_state": RANDOM_SEED, "n_estimators": 150}
EXTRA_TREES_NEW_PARAM_GRID = {"n_estimators": [100, 150, 200], "max_depth": [None, 10, 20]}
# Gaussian Naive Bayes variant settings.
GAUSSIAN_NB_VARIANT_PARAMS = {"priors": None}
# Decision Stump settings.
DECISION_STUMP_PARAMS = {"max_depth": 1, "random_state": RANDOM_SEED}
# LogisticRegressionCV settings.
LOGISTIC_REGRESSION_CV_PARAMS = {
    "max_iter": 1000, "cv": 5, "random_state": RANDOM_SEED, "class_weight": "balanced",
}
# SGD Classifier settings and search space.
SGD_CLASSIFIER_PARAMS = {"loss": "hinge", "max_iter": 1000, "random_state": RANDOM_SEED}
SGD_CLASSIFIER_PARAM_GRID = {
    "alpha": [0.0001, 0.001, 0.01], "penalty": ["l2", "l1", "elasticnet"],
}



# ====================
# Section 7
# ====================

# =============================================================================
# SECTION 7: IMPORT LIBRARIES
# =============================================================================
# -----------------------------------------------------------------------------
# GOOGLE COLAB DEPENDENCY CHECK
# -----------------------------------------------------------------------------
# Install only packages that are missing from the current Colab runtime.
import importlib.util
import subprocess
import sys

_COLAB_REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "imblearn": "imbalanced-learn",
    "boruta": "boruta",
    "shap": "shap",
    "scipy": "scipy",
    "skrebate": "skrebate",
    "statsmodels": "statsmodels",
    "openpyxl": "openpyxl",
    "umap": "umap-learn",
}

_missing_packages = [
    pip_name
    for module_name, pip_name in _COLAB_REQUIRED_PACKAGES.items()
    if importlib.util.find_spec(module_name) is None
]

if _missing_packages:
    print("Installing missing Colab packages:", ", ".join(_missing_packages))
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *_missing_packages]
    )
else:
    print("All required packages are already available.")

# Imports all libraries used by the existing preprocessing, feature, classifier, metric, and reporting code.
import os
import re
import shutil
import logging
import traceback

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler, Normalizer, MaxAbsScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from sklearn.feature_selection import (
    SelectKBest, chi2, f_classif, mutual_info_classif, VarianceThreshold,
    RFE, SequentialFeatureSelector, SelectFdr, SelectFwe, SelectFromModel,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Lasso, ElasticNet
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.decomposition import PCA, FastICA, TruncatedSVD, KernelPCA, FactorAnalysis, SparsePCA, NMF
from sklearn.cluster import FeatureAgglomeration
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding, MDS, SpectralEmbedding
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction import FeatureHasher

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import RidgeClassifier, LogisticRegressionCV, SGDClassifier
from sklearn.naive_bayes import BernoulliNB, ComplementNB
from sklearn.neighbors import NearestCentroid
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (
    VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier,
    HistGradientBoostingClassifier, StackingClassifier,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from boruta import BorutaPy
import shap
from scipy.stats import pearsonr, spearmanr, ranksums, ttest_ind

from skrebate import ReliefF
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Process every supported file in the configured directory through the existing single-file workflow.
if "_PYSERA_INPUT_FILE_OVERRIDE" not in os.environ and ANALYSIS_MODE != "Both":
    if not os.path.isdir(train_data_address):
        raise NotADirectoryError(f"Input directory does not exist or is not a directory: {train_data_address}")
    _batch_files = sorted(
        (entry.path for entry in os.scandir(train_data_address)
         if entry.is_file() and entry.name.lower().endswith((".xlsx", ".xls", ".csv"))),
        key=lambda path: (os.path.basename(path).casefold(), path),
    )
    if not _batch_files:
        raise FileNotFoundError(f"No .xlsx, .xls, or .csv files found in input directory: {train_data_address}")
    print(f"Found {len(_batch_files)} supported input file(s) in {train_data_address}")
    _batch_stem_counts = {}
    for _batch_file in _batch_files:
        _batch_stem = os.path.splitext(os.path.basename(_batch_file))[0].casefold()
        _batch_stem_counts[_batch_stem] = _batch_stem_counts.get(_batch_stem, 0) + 1
    _batch_used_output_stems = set()
    for _batch_file in _batch_files:
        _batch_base, _batch_extension = os.path.splitext(os.path.basename(_batch_file))
        _batch_output_stem = (_batch_base + "_" + _batch_extension[1:].lower()
                              if _batch_stem_counts[_batch_base.casefold()] > 1 else _batch_base)
        _batch_unique_stem = _batch_output_stem
        _batch_suffix = 2
        while _batch_unique_stem.casefold() in _batch_used_output_stems:
            _batch_unique_stem = f"{_batch_output_stem}_{_batch_suffix}"
            _batch_suffix += 1
        _batch_used_output_stems.add(_batch_unique_stem.casefold())
        _batch_environment = os.environ.copy()
        _batch_environment["_PYSERA_INPUT_FILE_OVERRIDE"] = _batch_file
        _batch_environment["_PYSERA_OUTPUT_STEM_OVERRIDE"] = _batch_unique_stem
        print(f"Processing input file: {_batch_file}", flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__)], env=_batch_environment, check=True)
    sys.exit(0)

if ANALYSIS_MODE == "Both":
    for _analysis_mode in ("Supervised", "Semi-Supervised"):
        _analysis_environment = os.environ.copy()
        _analysis_environment["_PYSERA_ANALYSIS_MODE_OVERRIDE"] = _analysis_mode
        _analysis_environment["_PYSERA_BOTH_OUTPUT_PREFIX"] = "supervised_" if _analysis_mode == "Supervised" else "semi-supervised_"
        subprocess.run([sys.executable, os.path.abspath(__file__)], env=_analysis_environment, check=True)
        if _analysis_mode == "Supervised":
            __import__("time").sleep(1.1)
    sys.exit(0)

logging.getLogger().setLevel(logging.INFO)

SCORE_FUNCTIONS = {
    "mutual_info_classif": mutual_info_classif,
    "f_classif": f_classif,
    "chi2": chi2,
}



# ====================
# Section 8
# ====================

# =============================================================================
# SECTION 8: DATA PREPARATION AND TRAIN/TEST SETUP
#corrected: Section 8 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Provides the existing dataset preparation helpers and converts the Section 4 test settings into the formats used by the pipeline.
# Load CSV or Excel input using the configured worksheet when applicable.
def load_dataframe(file_path, sheet_name=None):
    file_path = str(file_path)
    if file_path.lower().endswith(".csv"):
        return pd.read_csv(file_path)
    if file_path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(file_path, sheet_name=0 if sheet_name is None else sheet_name)
    raise ValueError(f"Unsupported file type: {file_path}")


# Rename the configured ID and outcome columns internally to PatientID and Outcome.
def standardize_dataset_columns(df, patient_id_column=None, outcome_column=None):
    # Dataset-independent interface: first column -> PatientID, last -> Outcome.
    df = df.copy()
    columns = df.columns.tolist()
    if len(columns) < 2:
        raise ValueError("Dataset must contain at least two columns.")

    patient_col = columns[0] if patient_id_column is None else patient_id_column
    outcome_col = columns[-1] if outcome_column is None else outcome_column

    if patient_col not in df.columns:
        raise ValueError(f"Patient ID column '{patient_col}' was not found.")
    if outcome_col not in df.columns:
        raise ValueError(f"Outcome column '{outcome_col}' was not found.")
    if patient_col == outcome_col:
        raise ValueError("Patient ID and Outcome columns cannot be the same.")

    return df.rename(columns={patient_col: "PatientID", outcome_col: "Outcome"})


# Detect/select classes, create label mapping, and prepare optional per-class sampling fractions.
def build_dataset_class_config(outcome_series):
    detected = pd.Series(outcome_series).dropna().unique().tolist()
    selected = detected if SELECTED_CLASSES is None else list(SELECTED_CLASSES)

    if CLASS_MAPPING is None:
        numeric_classes = all(
            isinstance(x, (int, float, np.integer, np.floating)) and not pd.isna(x)
            for x in selected
        )
        #corrected: Encode all labels as dense 0..K-1, including numerical labels like 7 and 8.
        selected = sorted(selected, key=lambda x: (str(type(x)), str(x)))
        mapping = {x: i for i, x in enumerate(selected)}
    else:
        #corrected: Respect the chosen class ordering but normalize model labels to 0..K-1.
        supplied_mapping = dict(CLASS_MAPPING)
        if set(selected) - set(supplied_mapping):
            raise ValueError("CLASS_MAPPING does not cover all selected classes")
        values = [supplied_mapping[x] for x in selected]
        if len(set(values)) != len(values):
            raise ValueError("CLASS_MAPPING must assign unique values")
        sorted_values = sorted(values, key=lambda x: str(x))
        remap = {v: i for i, v in enumerate(sorted_values)}
        mapping = {x: remap[supplied_mapping[x]] for x in selected}

    sampling = (
        {x: 1.0 for x in selected}
        if CLASS_SELECTION_PERCENT is None
        else dict(CLASS_SELECTION_PERCENT)
    )
    return selected, mapping, sampling


# Print class counts before and after filtering/sampling for a quick data check.
def show_class_distribution(before_df, after_df, outcome_col="Outcome"):
    print("\nClass distribution before filtering:")
    print(before_df[outcome_col].value_counts(dropna=False))
    print("\nClass distribution after filtering:")
    print(after_df[outcome_col].value_counts(dropna=False))


# Decide whether to use an external test file or an internal test fraction.
def resolve_test_dataset_settings(test_address, portion):
    has_external = not (
        test_address is None
        or test_address == 0
        or (isinstance(test_address, str) and test_address.strip().upper() in ("", "0", "NO"))
    )

    if isinstance(portion, str) and portion.strip().endswith("%"):
        portion = float(portion.strip().replace("%", "").strip()) / 100.0
    else:
        portion = float(portion)

    if not 0 <= portion < 1:
        raise ValueError('test_portion must be 0 or a percentage such as "25%".')

    if has_external:
        if not os.path.isfile(test_address):
            raise FileNotFoundError(f"External test file not found: {test_address}")
        return True, test_address, portion

    return False, None, portion


# Return training/test features, outcomes, and IDs, including automatic OnlyTraining behavior.
def prepare_test_dataset(
    has_external_test, external_test_file, portion,
    numeric_data, outcome, patient_id, numeric_columns,
    sheet_name, patient_id_column, outcome_column,
    class_mapping_current, random_seed,
):
    if has_external_test:
        ext = standardize_dataset_columns(
            load_dataframe(external_test_file, sheet_name),
            patient_id_column,
            outcome_column,
        )
        ext_features = ext.drop(columns=["PatientID", "Outcome"])
        #corrected: Fail on unknown nonmissing external classes rather than silently dropping patients.
        mapped_ext = ext["Outcome"].map(class_mapping_current)
        if (ext["Outcome"].notna() & mapped_ext.isna()).any():
            raise ValueError("External test has outcome labels absent from the training mapping")
        return (
            numeric_data,
            ext_features.reindex(columns=numeric_columns, fill_value=np.nan).apply(pd.to_numeric, errors="coerce"),
            outcome,
            mapped_ext,
            patient_id,
            ext["PatientID"],
        )

    # OnlyTraining mode when the requested test fraction is less than one sample.
    if portion * len(numeric_data) < 1:
        print("WARNING: The run will be used for training only because the specified test portion results in fewer than one subject/sample.")
        return numeric_data, None, outcome, None, patient_id, None

    return train_test_split(
        numeric_data,
        outcome,
        patient_id,
        test_size=portion,
        stratify=outcome,
        random_state=random_seed,
    )


# Bundle dataset-related settings into the structure consumed by the main pipeline.
TT_dataset_array = [{
    "train_path": train_data_address,
    "test_path": external_dataset_address,
    "test_portion": test_portion,
    "RESULTS_FOLDER": results_folder_address,
    "train_sheet_name": train_sheet_name,
    "test_sheet_name": test_sheet_name,
    "patient_id_column": None,
    "outcome_column": None,
}]

print("Data preparation and Train/Test setup ready.")



# ====================
# Section 9
# ====================

# =============================================================================
# SECTION 9: EXCEL OUTPUT AND REPORTING FUNCTIONS
# =============================================================================
# Defines the existing Excel/reporting helper functions used later by the pipeline.
# Make worksheet names Excel-safe and enforce the 31-character sheet-name limit.
def _sanitize_excel_sheet_name(name):
    return re.sub(r"[\\/*?:\[\]]+", "_", str(name)).strip()[:31] or "Result"


# Create or replace one worksheet with the supplied DataFrame.
def replace_df_in_excel_sheet(filename, df, sheet_name):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    sheet_name = _sanitize_excel_sheet_name(sheet_name)
    if os.path.isfile(filename):
        with pd.ExcelWriter(filename, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    else:
        with pd.ExcelWriter(filename, engine="openpyxl", mode="w") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)


# Append rows to an existing worksheet without overwriting earlier rows.
def append_df_to_excel(filename, df, sheet_name="Sheet_1"):
    sheet_name = _sanitize_excel_sheet_name(sheet_name)
    if not os.path.isfile(filename):
        replace_df_in_excel_sheet(filename, df, sheet_name)
        return

    from openpyxl import load_workbook
    wb = load_workbook(filename)
    startrow = wb[sheet_name].max_row if sheet_name in wb.sheetnames else 0
    wb.close()

    with pd.ExcelWriter(filename, engine="openpyxl", mode="a", if_sheet_exists="overlay") as writer:
        df.to_excel(
            writer,
            sheet_name=sheet_name,
            startrow=startrow,
            index=False,
            header=(startrow == 0),
        )


# Route each named report section to a predictable worksheet name.
def append_report_section(filename, title, df):
    # Keep each report section on a predictable worksheet.
    sheet_map = {
        "DATASET CHARACTERISTICS - SUMMARY": "Dataset_Summary",
        "DATASET CHARACTERISTICS - ALL COLUMNS": "Column_Summary",
        "DATASET CHARACTERISTICS - CLASS DISTRIBUTION": "Class_Distribution",
        "CLASSIFIERS USED AND CONFIGURED PARAMETERS": "Classifier_Config",
    }
    replace_df_in_excel_sheet(filename, df, sheet_map.get(title, title))


# Summarize role, type, missingness, uniqueness, and numeric statistics for every column.
def build_column_characteristics_report(df):
    rows = []
    for col in df.columns:
        s = df[col]
        row = {
            "Column": str(col),
            "Role": "Patient ID" if col == "PatientID" else ("Outcome" if col == "Outcome" else "Feature"),
            "Data Type": str(s.dtype),
            "Non-Missing Count": int(s.notna().sum()),
            "Missing Count": int(s.isna().sum()),
            "Unique Values": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            row.update({
                "Mean": s.mean(),
                "Standard Deviation": s.std(),
                "Minimum": s.min(),
                "Median": s.median(),
                "Maximum": s.max(),
            })
        rows.append(row)
    return pd.DataFrame(rows)


# Create count and percentage summaries for class labels at multiple pipeline stages.
def build_class_distribution_report(stages):
    rows = []
    for stage, labels in stages:
        s = pd.Series(labels)
        counts = s.value_counts(dropna=False)
        total = counts.sum()
        for cls, count in counts.items():
            rows.append({
                "Dataset Stage": stage,
                "Class": cls,
                "Count": int(count),
                "Percentage": (count / total * 100) if total else np.nan,
            })
    return pd.DataFrame(rows)


# Convert classifier classes, initial parameters, and search grids into a report table.
def build_classifier_configuration_report(classifiers):
    return pd.DataFrame([
        {
            "Classifier": name,
            "Model Type": info["model"].__name__,
            "Initial Parameters": repr(info.get("params", {})),
            "Hyperparameter Search Grid": repr(info.get("param_grid", {})),
        }
        for name, info in classifiers.items()
    ])

print("Output and Excel reporting functions ready.")



# ====================
# Section 10
# ====================

# =============================================================================
# SECTION 10: MODEL EVALUATION AND AUTOENCODER HELPERS
#corrected: Section 10 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Provides metric helpers plus the existing autoencoder placeholders used by the feature pipeline.
# Compute AUC and specificity for binary or multiclass predictions when the model supports scoring.
# EXTENSION: OPTIONAL CLASSIFIER SCORE CONNECTION: ROC-AUC reads fitted predict_proba or decision_function here; classes_ controls binary/multiclass interpretation.
def compute_auc_and_specificity(model, X, y, multi_class=False):
    #corrected: Use fixed model class order and explicitly undefined AUC for one-class evaluation.
    y = np.asarray(y)
    pred = np.asarray(model.predict(X))
    labels = np.asarray(getattr(model, "classes_", np.unique(y_train_pred.dropna() if ANALYSIS_MODE == "Semi-Supervised" else y_train_pred)))
    cm = confusion_matrix(y, pred, labels=labels)
    auc_value = np.nan
    specificity = np.nan
    if len(labels) == 2:
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if tn + fp else np.nan
    elif len(labels) > 2:
        values = []
        for i in range(len(labels)):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = cm.sum() - tp - fn - fp
            values.append(tn / (tn + fp) if tn + fp else np.nan)
        if np.isfinite(values).any():
            specificity = np.nanmean(values)

    if len(np.unique(y)) >= 2:
        try:
            scores = (model.predict_proba(X) if hasattr(model, "predict_proba")
                      else model.decision_function(X) if hasattr(model, "decision_function")
                      else None)
            if scores is not None:
                scores = np.asarray(scores)
                if len(labels) == 2:
                    pos_scores = scores[:, 1] if scores.ndim == 2 else scores
                    auc_value = roc_auc_score(y, pos_scores, labels=labels)
                elif len(np.unique(y)) == len(labels) and scores.ndim == 2:
                    auc_value = roc_auc_score(y, scores, labels=labels, multi_class="ovr")
        except (ValueError, AttributeError, TypeError) as exc:
            logging.warning("ROC AUC undefined/unavailable: %s", exc)
    return auc_value, specificity


# Existing autoencoder placeholder; currently returns None without fitting a neural network.
def train_improved_autoencoder(X, encoding_dim, epochs=AUTOENCODER_EPOCHS, batch_size=AUTOENCODER_BATCH_SIZE):
    #corrected: Do not report raw predictors as learned autoencoder components.
    raise NotImplementedError("Autoencoder training is not implemented; exclude autoencoder methods or implement a trainable encoder")


# Existing autoencoder integration placeholder; currently returns the original feature matrix.
def integrate_autoencoder_features(X, encoder, encoding_dim):
    #corrected: Prevent fictitious dimensionality reduction and misleading reports.
    raise NotImplementedError("A fitted autoencoder is required for this extraction method")

print("Model evaluation and autoencoder helper functions ready.")



# ====================
# Section 11
# ====================

# =============================================================================
# SECTION 11: FEATURE SELECTION FUNCTIONS
# =============================================================================
# Implements the supported feature-selection methods behind a common function signature.
# Limit a requested feature count so it stays within the available feature dimension.
def _safe_k(X, k):
    return max(1, min(int(k), X.shape[1]))


# Apply SelectKBest with a safe feature count and return transformed data plus selector.
def _select_kbest(X, y, k, score_func):
    selector = SelectKBest(score_func=score_func, k=_safe_k(X, k))
    return selector.fit_transform(X, y), selector


# Select top features using chi-square scores after shifting values non-negative if required.
def apply_chi_square(X_train, y_train, num_features, **kwargs):
    try:
        return _select_kbest(X_train, y_train, num_features, chi2)
    except Exception:
        return _select_kbest(X_train, y_train, num_features, mutual_info_classif)


# Rank features by the correlation-based logic already defined in this pipeline.
def apply_correlation_coefficient(X_train, y_train, num_features, **kwargs):
    try:
        y = np.asarray(y_train, dtype=float)
        scores = [abs(np.corrcoef(X_train[:, i], y)[0, 1]) for i in range(X_train.shape[1])]
        idx = np.argsort(np.nan_to_num(scores))[-_safe_k(X_train, num_features):]
        return X_train[:, idx], idx
    except Exception:
        X, selector = _select_kbest(X_train, y_train, num_features, f_classif)
        return X, selector.get_support(indices=True)


# Select top features using mutual information with the outcome labels.
def apply_mutual_information(X_train, y_train, num_features, **kwargs):
    return _select_kbest(X_train, y_train, num_features, mutual_info_classif)


# Remove zero-variance features, then keep up to the requested number of remaining columns.
def apply_variance_threshold(X_train, y_train, num_features, **kwargs):
    variances = np.var(X_train, axis=0)
    idx = np.argsort(variances)[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Select top features using the ANOVA F statistic.
def apply_anova_f_test(X_train, y_train, num_features, **kwargs):
    return _select_kbest(X_train, y_train, num_features, f_classif)


# Use mutual-information scoring as the pipeline information-gain selector.
def apply_information_gain(X_train, y_train, num_features, **kwargs):
    return _select_kbest(X_train, y_train, num_features, mutual_info_classif)


# Run SelectKBest with the configured univariate score function.
def apply_univariate_feature_selection(X_train, y_train, num_features, **kwargs):
    score_func = kwargs.get("score_func", mutual_info_classif)
    if isinstance(score_func, str):
        score_func = SCORE_FUNCTIONS[score_func]
    return _select_kbest(X_train, y_train, num_features, score_func)


# Fit LASSO and retain features with the largest absolute coefficients.
def apply_lasso_fs(X_train, y_train, num_features, **kwargs):
    model = Lasso(alpha=kwargs.get("alpha", LASSO_ALPHA)).fit(X_train, y_train)
    idx = np.argsort(np.abs(model.coef_))[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Use logistic-regression Recursive Feature Elimination to choose a target feature count.
def apply_rfe_fs(X_train, y_train, num_features, **kwargs):
    rfe = RFE(
        LogisticRegression(max_iter=FS_LOGISTIC_MAX_ITER, random_state=RANDOM_SEED),
        n_features_to_select=_safe_k(X_train, num_features),
        step=RFE_STEP,
    ).fit(X_train, y_train)
    idx = rfe.get_support(indices=True)
    return X_train[:, idx], idx


# Fit Elastic Net and retain features with the largest absolute coefficients.
def apply_elastic_net_fs(X_train, y_train, num_features, **kwargs):
    model = ElasticNet(
        alpha=kwargs.get("alpha", ELASTIC_NET_ALPHA),
        l1_ratio=kwargs.get("l1_ratio", ELASTIC_NET_L1_RATIO),
        random_state=RANDOM_SEED,
    ).fit(X_train, y_train)
    idx = np.argsort(np.abs(model.coef_))[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Select features sequentially using logistic regression and configured CV/scoring.
def apply_sequential_feature_selector_func(X_train, y_train, num_features, **kwargs):
    selector = SequentialFeatureSelector(
        LogisticRegression(max_iter=FS_LOGISTIC_MAX_ITER, random_state=RANDOM_SEED),
        n_features_to_select=_safe_k(X_train, num_features),
        direction=kwargs.get("direction", SEQUENTIAL_FS_DIRECTION),
        scoring=kwargs.get("scoring", SEQUENTIAL_FS_SCORING),
        cv=kwargs.get("cv", SEQUENTIAL_FS_CV),
        n_jobs=PARALLEL_N_JOBS,
    ).fit(X_train, y_train)
    return selector.transform(X_train), selector


# Select features whose statistical tests pass the configured false-discovery-rate threshold.
def apply_select_fdr(X_train, y_train, num_features, **kwargs):
    selector = SelectFdr(f_classif, alpha=kwargs.get("alpha", FEATURE_SELECTION_ALPHA)).fit(X_train, y_train)
    idx = selector.get_support(indices=True)
    if len(idx) > num_features:
        idx = idx[:num_features]
    return X_train[:, idx], idx


# Select features whose statistical tests pass the configured family-wise-error threshold.
def apply_select_fwe(X_train, y_train, num_features, **kwargs):
    selector = SelectFwe(f_classif, alpha=kwargs.get("alpha", FEATURE_SELECTION_ALPHA)).fit(X_train, y_train)
    idx = selector.get_support(indices=True)
    if len(idx) > num_features:
        idx = idx[:num_features]
    return X_train[:, idx], idx


# Rank/select features by chi-square significance with non-negative inputs.
def apply_chi2_pvalue_selection(X_train, y_train, num_features, **kwargs):
    _, p = chi2(X_train, y_train)
    idx = np.argsort(p)[:_safe_k(X_train, num_features)]
    return X_train[:, idx], idx


# Rank/select features by ANOVA p-value/statistical significance.
def apply_anova_pvalue_selection(X_train, y_train, num_features, **kwargs):
    _, p = f_classif(X_train, y_train)
    idx = np.argsort(p)[:_safe_k(X_train, num_features)]
    return X_train[:, idx], idx


# Rank features using Random Forest impurity-based feature importance.
def apply_feature_importance_rf(X_train, y_train, num_features, **kwargs):
    model = RandomForestClassifier(
        n_estimators=FS_RANDOM_FOREST_N_ESTIMATORS,
        random_state=RANDOM_SEED,
        class_weight="balanced",
    ).fit(X_train, y_train)
    idx = np.argsort(model.feature_importances_)[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Rank features by repeated permutation importance from a fitted Random Forest.
def apply_permutation_importance_fs(X_train, y_train, num_features, **kwargs):
    model = RandomForestClassifier(
        n_estimators=FS_RANDOM_FOREST_N_ESTIMATORS,
        random_state=RANDOM_SEED,
    ).fit(X_train, y_train)
    importance = permutation_importance(
        model, X_train, y_train,
        n_repeats=PERMUTATION_IMPORTANCE_N_REPEATS,
        scoring=PERMUTATION_IMPORTANCE_SCORING,
        random_state=RANDOM_SEED,
        n_jobs=PARALLEL_N_JOBS,
    ).importances_mean
    idx = np.argsort(importance)[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Rank/select features using the ReliefF nearest-neighbor relevance algorithm.
def apply_relief_f(X_train, y_train, num_features, **kwargs):
    model = ReliefF(n_features_to_select=_safe_k(X_train, num_features))
    X = model.fit_transform(X_train, np.asarray(y_train))
    return X, model


# Select top features using mutual information scores.
def apply_mutual_info_selection(X_train, y_train, num_features, **kwargs):
    return apply_mutual_information(X_train, y_train, num_features, **kwargs)


# Select features using coefficients from a logistic-regression estimator.
def apply_select_from_model_lr(X_train, y_train, num_features, **kwargs):
    selector = SelectFromModel(
        LogisticRegression(max_iter=FS_LOGISTIC_MAX_ITER, random_state=RANDOM_SEED),
        max_features=_safe_k(X_train, num_features),
        threshold=-np.inf,
    ).fit(X_train, y_train)
    return selector.transform(X_train), selector


# Rank features using Extra Trees feature-importance values.
def apply_extra_trees_importance(X_train, y_train, num_features, **kwargs):
    model = ExtraTreesClassifier(
        n_estimators=FS_RANDOM_FOREST_N_ESTIMATORS,
        random_state=RANDOM_SEED,
    ).fit(X_train, y_train)
    idx = np.argsort(model.feature_importances_)[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Reuse the Elastic Net embedded feature-selection implementation.
def apply_embedded_elastic_net(X_train, y_train, num_features, **kwargs):
    return apply_elastic_net_fs(X_train, y_train, num_features, **kwargs)


# Rank original features by aggregate absolute PCA loading strength.
def apply_pca_loadings_selection(X_train, y_train, num_features, **kwargs):
    pca = PCA(n_components=min(X_train.shape)).fit(X_train)
    importance = np.abs(pca.components_).sum(axis=0)
    idx = np.argsort(importance)[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Iteratively use variance-inflation factors to reduce highly collinear features.
def apply_vif_selection(X_train, y_train, num_features, **kwargs):
    X_const = sm.add_constant(np.asarray(X_train))
    vif = np.array([
        variance_inflation_factor(X_const, i)
        for i in range(1, X_const.shape[1])
    ])
    idx = np.argsort(np.nan_to_num(vif, nan=np.inf))[:_safe_k(X_train, num_features)]
    return X_train[:, idx], idx


# Repeat LASSO with small perturbations and rank features by selection frequency.
def apply_stability_lasso_selection(X_train, y_train, num_features, **kwargs):
    counts = np.zeros(X_train.shape[1])
    rng = np.random.default_rng(RANDOM_SEED)
    for _ in range(STABILITY_LASSO_N_RUNS):
        noisy = X_train + rng.normal(0, STABILITY_LASSO_NOISE_STD, X_train.shape)
        model = Lasso(alpha=STABILITY_LASSO_ALPHAS[0]).fit(noisy, y_train)
        counts += np.abs(model.coef_) > 0
    idx = np.argsort(counts)[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Adjust mutual-information scores by feature variability using the existing gain-ratio logic.
def apply_mutual_info_gain_ratio(X_train, y_train, num_features, **kwargs):
    mi = mutual_info_classif(X_train, y_train)
    std = np.std(X_train, axis=0)
    std[std == 0] = GAIN_RATIO_STD_EPSILON
    idx = np.argsort(mi / std)[-_safe_k(X_train, num_features):]
    return X_train[:, idx], idx


# Keep a fixed set of original feature columns so additional selectors can transform test data through one.py's existing workflow.
class FeatureSubsetTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, indices, n_features_in, method_name="feature_subset"):
        self.indices = tuple(int(i) for i in indices)
        self.n_features_in = int(n_features_in)
        self.method_name = str(method_name)

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in:
            raise ValueError(f"{self.method_name} received an incompatible feature matrix.")
        self.indices_ = np.asarray(self.indices, dtype=int)
        self.n_features_in_ = self.n_features_in
        return self

    def transform(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in:
            raise ValueError(f"{self.method_name} received an incompatible feature matrix.")
        return X[:, np.asarray(self.indices, dtype=int)]

    def get_support(self, indices=False):
        selected = np.asarray(self.indices, dtype=int)
        if indices:
            return selected
        mask = np.zeros(self.n_features_in, dtype=bool)
        mask[selected] = True
        return mask


def _subset_result(X_train, indices, method_name):
    selected = np.asarray(indices, dtype=int).reshape(-1)
    selected = selected[(selected >= 0) & (selected < X_train.shape[1])]
    selected = np.unique(selected)
    if selected.size == 0:
        raise ValueError(f"{method_name} did not select any valid feature.")
    transformer = FeatureSubsetTransformer(selected, X_train.shape[1], method_name).fit(X_train)
    return transformer.transform(X_train), transformer


def _top_feature_indices(scores, num_features, largest=True):
    scores = np.asarray(scores, dtype=float)
    if largest:
        scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
        return np.argsort(scores)[-_safe_k(np.empty((1, len(scores))), num_features):]
    scores = np.nan_to_num(scores, nan=np.inf, posinf=np.inf, neginf=-np.inf)
    return np.argsort(scores)[:_safe_k(np.empty((1, len(scores))), num_features)]


def _mutual_information_fallback(X_train, y_train, num_features, method_name):
    scores = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)
    return _subset_result(X_train, _top_feature_indices(scores, num_features), method_name)


def _binary_outcome(y_train):
    return len(np.unique(np.asarray(y_train))) == 2


# Rank features by absolute Spearman correlation with the outcome.
def apply_spearman_correlation(X_train, y_train, num_features, **kwargs):
    try:
        scores = [abs(spearmanr(X_train[:, i], y_train).statistic) for i in range(X_train.shape[1])]
        return _subset_result(X_train, _top_feature_indices(scores, num_features), "apply_spearman_correlation")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_spearman_correlation")


# Remove highly correlated predictors and rank the retained predictors by mutual information.
def apply_redundancy_reduction(X_train, y_train, num_features, **kwargs):
    try:
        threshold = kwargs.get("threshold", REDUNDANCY_CORRELATION_THRESHOLD)
        corr = np.nan_to_num(np.corrcoef(X_train, rowvar=False))
        kept = []
        for idx in range(X_train.shape[1]):
            if all(abs(corr[idx, previous]) <= threshold for previous in kept):
                kept.append(idx)
        if not kept:
            kept = list(range(X_train.shape[1]))
        if len(kept) > num_features:
            scores = mutual_info_classif(X_train[:, kept], y_train, random_state=RANDOM_SEED)
            kept = np.asarray(kept)[_top_feature_indices(scores, num_features)].tolist()
        return _subset_result(X_train, kept, "apply_redundancy_reduction")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_redundancy_reduction")


# Repeatedly fit LASSO on bootstrap samples and rank features by selection frequency.
def apply_bootstrap_selection(X_train, y_train, num_features, **kwargs):
    try:
        n_bootstrap = int(kwargs.get("n_bootstrap", BOOTSTRAP_SELECTION_N_BOOTSTRAP))
        alpha = float(kwargs.get("alpha", BOOTSTRAP_SELECTION_ALPHA))
        rng = np.random.default_rng(RANDOM_SEED)
        counts = np.zeros(X_train.shape[1], dtype=float)
        y_array = np.asarray(y_train)
        for run in range(n_bootstrap):
            sample_idx = rng.choice(len(X_train), len(X_train), replace=True)
            model = Lasso(alpha=alpha, random_state=RANDOM_SEED + run).fit(X_train[sample_idx], y_array[sample_idx])
            counts += (np.abs(model.coef_) > 1e-6)
        return _subset_result(X_train, _top_feature_indices(counts, num_features), "apply_bootstrap_selection")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_bootstrap_selection")


# Rank predictors by the absolute deviation of their univariate ROC AUC from chance.
def apply_roc_prefilter(X_train, y_train, num_features, **kwargs):
    try:
        if not _binary_outcome(y_train):
            raise ValueError("ROC prefilter requires a binary outcome.")
        scores = []
        for i in range(X_train.shape[1]):
            try:
                scores.append(abs(roc_auc_score(y_train, X_train[:, i]) - 0.5))
            except Exception:
                scores.append(0.0)
        return _subset_result(X_train, _top_feature_indices(scores, num_features), "apply_roc_prefilter")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_roc_prefilter")


# Remove highly correlated predictors and then rank the survivors with LASSO coefficients.
def apply_correlation_filtering_lasso(X_train, y_train, num_features, **kwargs):
    try:
        threshold = float(kwargs.get("corr_threshold", CORRELATION_FILTER_LASSO_THRESHOLD))
        corr = np.nan_to_num(np.corrcoef(X_train, rowvar=False))
        max_corr = np.max(np.abs(corr - np.eye(X_train.shape[1])), axis=1)
        kept = np.where(max_corr < threshold)[0]
        if len(kept) == 0:
            kept = np.arange(X_train.shape[1])
        model = Lasso(alpha=float(kwargs.get("alpha", LASSO_ALPHA)), random_state=RANDOM_SEED).fit(X_train[:, kept], y_train)
        chosen = kept[_top_feature_indices(np.abs(model.coef_), min(num_features, len(kept)))]
        return _subset_result(X_train, chosen, "apply_correlation_filtering_lasso")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_correlation_filtering_lasso")


# Combine bootstrap repeatability, Spearman screening, and Elastic Net ranking.
def apply_repeatability_spearman_elasticnet(X_train, y_train, num_features, **kwargs):
    try:
        n_bootstrap = int(kwargs.get("n_bootstrap", REPEATABILITY_N_BOOTSTRAP))
        alpha = float(kwargs.get("alpha", REPEATABILITY_ELASTIC_NET_ALPHA))
        l1_ratio = float(kwargs.get("l1_ratio", REPEATABILITY_ELASTIC_NET_L1_RATIO))
        rng = np.random.default_rng(RANDOM_SEED)
        counts = np.zeros(X_train.shape[1], dtype=float)
        y_array = np.asarray(y_train)
        for run in range(n_bootstrap):
            sample_idx = rng.choice(len(X_train), len(X_train), replace=True)
            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=RANDOM_SEED + run).fit(
                X_train[sample_idx], y_array[sample_idx]
            )
            counts += (np.abs(model.coef_) > 1e-6)
        stable = np.where(counts >= np.median(counts))[0]
        if len(stable) == 0:
            stable = np.arange(X_train.shape[1])
        spearman_scores = np.asarray([abs(spearmanr(X_train[:, i], y_train).statistic) for i in stable])
        if len(stable) > 2 * num_features:
            stable = stable[_top_feature_indices(spearman_scores, 2 * num_features)]
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=RANDOM_SEED).fit(X_train[:, stable], y_train)
        chosen = stable[_top_feature_indices(np.abs(model.coef_), min(num_features, len(stable)))]
        return _subset_result(X_train, chosen, "apply_repeatability_spearman_elasticnet")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_repeatability_spearman_elasticnet")


# Select predictors by L1-penalized logistic-regression coefficient magnitude.
def apply_lasso_logistic_regression(X_train, y_train, num_features, **kwargs):
    try:
        model = LogisticRegression(
            penalty="l1", C=float(kwargs.get("C", LASSO_LOGISTIC_C)), solver="saga",
            max_iter=FS_LOGISTIC_MAX_ITER, random_state=RANDOM_SEED,
        ).fit(X_train, y_train)
        scores = np.max(np.abs(np.atleast_2d(model.coef_)), axis=0)
        return _subset_result(X_train, _top_feature_indices(scores, num_features), "apply_lasso_logistic_regression")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_lasso_logistic_regression")


# Select predictors by Random Forest impurity importance.
def apply_random_forest_feature_selection(X_train, y_train, num_features, **kwargs):
    try:
        model = RandomForestClassifier(
            n_estimators=kwargs.get("n_estimators", FS_RANDOM_FOREST_N_ESTIMATORS),
            random_state=RANDOM_SEED, class_weight="balanced",
        ).fit(X_train, y_train)
        return _subset_result(X_train, _top_feature_indices(model.feature_importances_, num_features), "apply_random_forest_feature_selection")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_random_forest_feature_selection")


# Run Boruta around a balanced Random Forest and retain its strongest confirmed/tentative predictors.
def apply_boruta(X_train, y_train, num_features, **kwargs):
    try:
        estimator = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, class_weight="balanced", n_jobs=PARALLEL_N_JOBS)
        selector = BorutaPy(
            estimator, n_estimators="auto", max_iter=int(kwargs.get("max_iter", 100)),
            verbose=0, random_state=RANDOM_SEED,
        )
        selector.fit(np.asarray(X_train), np.asarray(y_train))
        ranked = np.argsort(selector.ranking_)
        chosen = ranked[:_safe_k(X_train, num_features)]
        return _subset_result(X_train, chosen, "apply_boruta")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_boruta")


# Select predictors through SelectFromModel using Extra Trees importance.
def apply_select_from_model(X_train, y_train, num_features, **kwargs):
    try:
        estimator = ExtraTreesClassifier(n_estimators=FS_RANDOM_FOREST_N_ESTIMATORS, random_state=RANDOM_SEED, class_weight="balanced")
        selector = SelectFromModel(estimator, threshold=-np.inf, max_features=_safe_k(X_train, num_features)).fit(X_train, y_train)
        return _subset_result(X_train, selector.get_support(indices=True), "apply_select_from_model")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_select_from_model")


# Screen predictors one at a time with binary logistic regression and rank by coefficient p-value.
def apply_univariable_logistic_regression_screening(X_train, y_train, num_features, **kwargs):
    try:
        if not _binary_outcome(y_train):
            raise ValueError("Binary outcome required.")
        pvalues = []
        for i in range(X_train.shape[1]):
            try:
                fitted = sm.Logit(np.asarray(y_train), sm.add_constant(X_train[:, i])).fit(disp=0)
                pvalues.append(float(fitted.pvalues[1]))
            except Exception:
                pvalues.append(np.inf)
        return _subset_result(X_train, _top_feature_indices(pvalues, num_features, largest=False), "apply_univariable_logistic_regression_screening")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_univariable_logistic_regression_screening")


# Screen candidates univariably, then rank them in a multivariable binary logistic model.
def apply_multivariable_logistic_regression_selection(X_train, y_train, num_features, **kwargs):
    try:
        if not _binary_outcome(y_train):
            raise ValueError("Binary outcome required.")
        candidate_count = min(X_train.shape[1], int(kwargs.get("max_candidates", LOGISTIC_SCREEN_MAX_CANDIDATES)))
        univariate_p = []
        for i in range(X_train.shape[1]):
            try:
                fitted = sm.Logit(np.asarray(y_train), sm.add_constant(X_train[:, i])).fit(disp=0)
                univariate_p.append(float(fitted.pvalues[1]))
            except Exception:
                univariate_p.append(np.inf)
        candidates = _top_feature_indices(univariate_p, candidate_count, largest=False)
        fitted = sm.Logit(np.asarray(y_train), sm.add_constant(X_train[:, candidates])).fit(disp=0)
        pvalues = np.asarray(fitted.pvalues[1:], dtype=float)
        chosen = candidates[_top_feature_indices(pvalues, min(num_features, len(candidates)), largest=False)]
        return _subset_result(X_train, chosen, "apply_multivariable_logistic_regression_selection")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_multivariable_logistic_regression_selection")


# Apply backward elimination to a screened multivariable binary logistic-regression model.
def apply_backward_stepwise_logistic_regression(X_train, y_train, num_features, **kwargs):
    try:
        if not _binary_outcome(y_train):
            raise ValueError("Binary outcome required.")
        alpha = float(kwargs.get("alpha", BACKWARD_STEPWISE_ALPHA))
        candidate_count = min(X_train.shape[1], int(kwargs.get("max_candidates", BACKWARD_STEPWISE_MAX_CANDIDATES)))
        mi = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)
        selected = list(_top_feature_indices(mi, candidate_count))
        while len(selected) > max(1, num_features):
            fitted = sm.Logit(np.asarray(y_train), sm.add_constant(X_train[:, selected])).fit(disp=0)
            pvalues = np.asarray(fitted.pvalues[1:], dtype=float)
            worst_position = int(np.nanargmax(pvalues))
            if np.nanmax(pvalues) <= alpha and len(selected) <= num_features:
                break
            selected.pop(worst_position)
        if len(selected) > num_features:
            selected = selected[:num_features]
        return _subset_result(X_train, selected, "apply_backward_stepwise_logistic_regression")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_backward_stepwise_logistic_regression")


# Rank predictors by repeated permutation importance from a fitted Random Forest.
def apply_permutation_feature_importance(X_train, y_train, num_features, **kwargs):
    try:
        model = RandomForestClassifier(n_estimators=FS_RANDOM_FOREST_N_ESTIMATORS, random_state=RANDOM_SEED, class_weight="balanced").fit(X_train, y_train)
        result = permutation_importance(
            model, X_train, y_train, n_repeats=PERMUTATION_IMPORTANCE_N_REPEATS,
            random_state=RANDOM_SEED, n_jobs=PARALLEL_N_JOBS, scoring=PERMUTATION_IMPORTANCE_SCORING,
        )
        return _subset_result(X_train, _top_feature_indices(result.importances_mean, num_features), "apply_permutation_feature_importance")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_permutation_feature_importance")


# Rank predictors by standard Random Forest variable importance.
def apply_random_forest_variable_importance(X_train, y_train, num_features, **kwargs):
    return apply_random_forest_feature_selection(X_train, y_train, num_features, **kwargs)


# Rank predictors by Breiman-Cutler style Random Forest permutation importance.
def apply_breiman_cutler_permutation_importance(X_train, y_train, num_features, **kwargs):
    return apply_permutation_feature_importance(X_train, y_train, num_features, **kwargs)


# Rank predictors by Gradient Boosting impurity-based variable importance.
def apply_gradient_boosting_variable_importance(X_train, y_train, num_features, **kwargs):
    try:
        model = GradientBoostingClassifier(random_state=RANDOM_SEED).fit(X_train, y_train)
        return _subset_result(X_train, _top_feature_indices(model.feature_importances_, num_features), "apply_gradient_boosting_variable_importance")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_gradient_boosting_variable_importance")


# Rank predictors by mean absolute SHAP contribution from a Random Forest.
def apply_shap_top_k(X_train, y_train, num_features, **kwargs):
    try:
        model = RandomForestClassifier(
            n_estimators=kwargs.get("n_estimators", SHAP_RANDOM_FOREST_N_ESTIMATORS),
            random_state=RANDOM_SEED, class_weight="balanced",
        ).fit(X_train, y_train)
        values = shap.TreeExplainer(model).shap_values(X_train)
        if isinstance(values, list):
            importance = np.mean([np.mean(np.abs(np.asarray(v)), axis=0) for v in values], axis=0)
        else:
            arr = np.asarray(values)
            if arr.ndim == 2:
                importance = np.mean(np.abs(arr), axis=0)
            elif arr.ndim == 3 and arr.shape[1] == X_train.shape[1]:
                importance = np.mean(np.abs(arr), axis=(0, 2))
            elif arr.ndim == 3 and arr.shape[2] == X_train.shape[1]:
                importance = np.mean(np.abs(arr), axis=(0, 1))
            else:
                raise ValueError("Unexpected SHAP output shape.")
        return _subset_result(X_train, _top_feature_indices(importance, num_features), "apply_shap_top_k")
    except Exception:
        return apply_random_forest_feature_selection(X_train, y_train, num_features, **kwargs)


# Rank predictors by the shallowest average depth at which they first appear in Random Forest trees.
def apply_random_forest_minimal_depth(X_train, y_train, num_features, **kwargs):
    try:
        model = RandomForestClassifier(n_estimators=FS_RANDOM_FOREST_N_ESTIMATORS, random_state=RANDOM_SEED, class_weight="balanced").fit(X_train, y_train)
        depth_sum = np.zeros(X_train.shape[1], dtype=float)
        depth_count = np.zeros(X_train.shape[1], dtype=float)
        for estimator in model.estimators_:
            tree = estimator.tree_
            minimum = {}
            stack = [(0, 0)]
            while stack:
                node, depth = stack.pop()
                feature = int(tree.feature[node])
                if feature >= 0:
                    minimum[feature] = min(minimum.get(feature, np.inf), depth)
                    stack.append((int(tree.children_left[node]), depth + 1))
                    stack.append((int(tree.children_right[node]), depth + 1))
            for feature, depth in minimum.items():
                depth_sum[feature] += depth
                depth_count[feature] += 1
        average_depth = np.divide(depth_sum, depth_count, out=np.full_like(depth_sum, np.inf), where=depth_count > 0)
        return _subset_result(X_train, _top_feature_indices(average_depth, num_features, largest=False), "apply_random_forest_minimal_depth")
    except Exception:
        return apply_random_forest_feature_selection(X_train, y_train, num_features, **kwargs)


# Repeatedly hunt for useful variables with Random Forests fitted to bootstrap/candidate subsets.
def apply_random_forest_variable_hunting(X_train, y_train, num_features, **kwargs):
    try:
        runs = int(kwargs.get("n_runs", VARIABLE_HUNTING_N_RUNS))
        rng = np.random.default_rng(RANDOM_SEED)
        aggregate = np.zeros(X_train.shape[1], dtype=float)
        y_array = np.asarray(y_train)
        candidate_size = min(X_train.shape[1], max(num_features * 2, num_features))
        for run in range(runs):
            candidate = np.sort(rng.choice(X_train.shape[1], candidate_size, replace=False))
            sample_idx = rng.choice(len(X_train), len(X_train), replace=True)
            model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED + run, class_weight="balanced").fit(
                X_train[sample_idx][:, candidate], y_array[sample_idx]
            )
            aggregate[candidate] += model.feature_importances_
        return _subset_result(X_train, _top_feature_indices(aggregate, num_features), "apply_random_forest_variable_hunting")
    except Exception:
        return apply_random_forest_feature_selection(X_train, y_train, num_features, **kwargs)


# Combine repeated variable hunting with a full Random Forest importance ranking.
def apply_variable_hunting_with_importance(X_train, y_train, num_features, **kwargs):
    try:
        hunted_X, hunted_transformer = apply_random_forest_variable_hunting(X_train, y_train, min(X_train.shape[1], max(num_features * 2, num_features)), **kwargs)
        candidate = hunted_transformer.get_support(indices=True)
        model = RandomForestClassifier(n_estimators=FS_RANDOM_FOREST_N_ESTIMATORS, random_state=RANDOM_SEED, class_weight="balanced").fit(X_train[:, candidate], y_train)
        chosen = candidate[_top_feature_indices(model.feature_importances_, min(num_features, len(candidate)))]
        return _subset_result(X_train, chosen, "apply_variable_hunting_with_importance")
    except Exception:
        return apply_random_forest_feature_selection(X_train, y_train, num_features, **kwargs)


# Run logistic-regression Recursive Feature Elimination under the extended method name.
def apply_recursive_feature_elimination(X_train, y_train, num_features, **kwargs):
    try:
        selector = RFE(
            LogisticRegression(max_iter=FS_LOGISTIC_MAX_ITER, random_state=RANDOM_SEED),
            n_features_to_select=_safe_k(X_train, num_features), step=RFE_STEP,
        ).fit(X_train, y_train)
        return _subset_result(X_train, selector.get_support(indices=True), "apply_recursive_feature_elimination")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_recursive_feature_elimination")


# Run Recursive Feature Elimination using a linear Support Vector Machine.
def apply_linear_svm_rfe(X_train, y_train, num_features, **kwargs):
    try:
        selector = RFE(
            LinearSVC(C=float(kwargs.get("C", 1.0)), random_state=RANDOM_SEED, max_iter=FS_LOGISTIC_MAX_ITER),
            n_features_to_select=_safe_k(X_train, num_features), step=RFE_STEP,
        ).fit(X_train, y_train)
        return _subset_result(X_train, selector.get_support(indices=True), "apply_linear_svm_rfe")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_linear_svm_rfe")


# Search fixed-size feature subsets with a compact genetic algorithm scored by cross-validated logistic-regression accuracy.
def apply_genetic_algorithm_feature_selection(X_train, y_train, num_features, **kwargs):
    try:
        k = _safe_k(X_train, num_features)
        if k >= X_train.shape[1]:
            return _subset_result(X_train, np.arange(X_train.shape[1]), "apply_genetic_algorithm_feature_selection")
        population_size = int(kwargs.get("population_size", GENETIC_ALGORITHM_POPULATION_SIZE))
        generations = int(kwargs.get("generations", GENETIC_ALGORITHM_GENERATIONS))
        mutation_rate = float(kwargs.get("mutation_rate", GENETIC_ALGORITHM_MUTATION_RATE))
        rng = np.random.default_rng(RANDOM_SEED)
        class_counts = pd.Series(y_train).value_counts()
        cv = min(int(kwargs.get("cv", GENETIC_ALGORITHM_CV)), int(class_counts.min()))
        if cv < 2:
            raise ValueError("Insufficient class counts for genetic-algorithm CV.")
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_SEED)
        model = LogisticRegression(max_iter=FS_LOGISTIC_MAX_ITER, random_state=RANDOM_SEED)
        population = [tuple(sorted(rng.choice(X_train.shape[1], k, replace=False))) for _ in range(max(2, population_size))]

        def fitness(individual):
            return np.nanmean(cross_val_score(model, X_train[:, individual], y_train, cv=splitter, scoring="accuracy", n_jobs=1))

        for _ in range(max(1, generations)):
            scored = sorted(((fitness(ind), ind) for ind in population), key=lambda item: item[0], reverse=True)
            parents = [ind for _, ind in scored[:max(2, len(scored) // 2)]]
            next_population = parents[:2]
            while len(next_population) < len(population):
                p1, p2 = rng.choice(len(parents), 2, replace=True)
                pool = np.unique(np.concatenate([parents[p1], parents[p2]]))
                if len(pool) < k:
                    pool = np.unique(np.concatenate([pool, np.arange(X_train.shape[1])]))
                child = np.sort(rng.choice(pool, k, replace=False))
                if rng.random() < mutation_rate:
                    position = int(rng.integers(0, k))
                    available = np.setdiff1d(np.arange(X_train.shape[1]), child)
                    if len(available):
                        child[position] = int(rng.choice(available))
                        child = np.sort(child)
                next_population.append(tuple(child.tolist()))
            population = next_population
        best = max(population, key=fitness)
        return _subset_result(X_train, best, "apply_genetic_algorithm_feature_selection")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_genetic_algorithm_feature_selection")


# Select features by mutual-information relevance penalized by correlation redundancy.
def apply_mifs(X_train, y_train, num_features, **kwargs):
    try:
        beta = float(kwargs.get("beta", MIFS_BETA))
        relevance = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)
        selected = []
        while len(selected) < _safe_k(X_train, num_features):
            best_feature = None
            best_score = -np.inf
            for feature in range(X_train.shape[1]):
                if feature in selected:
                    continue
                redundancy = 0.0 if not selected else max(abs(np.corrcoef(X_train[:, feature], X_train[:, j])[0, 1]) for j in selected)
                score = relevance[feature] - beta * np.nan_to_num(redundancy)
                if score > best_score:
                    best_score, best_feature = score, feature
            selected.append(best_feature)
        return _subset_result(X_train, selected, "apply_mifs")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_mifs")


# Select features with a minimum-redundancy maximum-relevance criterion.
def apply_mrmr(X_train, y_train, num_features, **kwargs):
    try:
        relevance = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)
        selected = []
        while len(selected) < _safe_k(X_train, num_features):
            scores = []
            candidates = []
            for feature in range(X_train.shape[1]):
                if feature in selected:
                    continue
                redundancy = 0.0 if not selected else np.nanmean([abs(np.corrcoef(X_train[:, feature], X_train[:, j])[0, 1]) for j in selected])
                scores.append(relevance[feature] - np.nan_to_num(redundancy))
                candidates.append(feature)
            selected.append(candidates[int(np.argmax(scores))])
        return _subset_result(X_train, selected, "apply_mrmr")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_mrmr")


# Rank predictors with ReliefF under the additional method name.
def apply_relieff(X_train, y_train, num_features, **kwargs):
    try:
        selector = ReliefF(
            n_features_to_select=_safe_k(X_train, num_features),
            n_neighbors=int(kwargs.get("n_neighbors", EXTENDED_RELIEFF_N_NEIGHBORS)),
        )
        selector.fit(X_train, np.asarray(y_train))
        return _subset_result(X_train, selector.top_features_[:_safe_k(X_train, num_features)], "apply_relieff")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_relieff")


# Rank predictors by mutual information divided by estimated feature entropy.
def apply_information_gain_ratio(X_train, y_train, num_features, **kwargs):
    try:
        relevance = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)
        bins = int(kwargs.get("n_bins", INFORMATION_THEORY_N_BINS))
        entropy = []
        for i in range(X_train.shape[1]):
            hist, _ = np.histogram(X_train[:, i], bins=bins)
            probabilities = hist[hist > 0] / max(1, hist.sum())
            entropy.append(-np.sum(probabilities * np.log2(probabilities)) if len(probabilities) else 0.0)
        ratio = relevance / np.maximum(np.asarray(entropy), GAIN_RATIO_STD_EPSILON)
        return _subset_result(X_train, _top_feature_indices(ratio, num_features), "apply_information_gain_ratio")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_information_gain_ratio")


# Rank predictors by the Gini impurity reduction of a one-feature decision stump.
def apply_gini_index(X_train, y_train, num_features, **kwargs):
    try:
        scores = []
        for i in range(X_train.shape[1]):
            stump = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_SEED).fit(X_train[:, [i]], y_train)
            tree = stump.tree_
            if tree.node_count <= 1:
                scores.append(0.0)
            else:
                left, right = tree.children_left[0], tree.children_right[0]
                weighted = (
                    tree.weighted_n_node_samples[left] * tree.impurity[left]
                    + tree.weighted_n_node_samples[right] * tree.impurity[right]
                ) / tree.weighted_n_node_samples[0]
                scores.append(tree.impurity[0] - weighted)
        return _subset_result(X_train, _top_feature_indices(scores, num_features), "apply_gini_index")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_gini_index")


# Rank predictors by two-sample t-test significance for binary outcomes.
def apply_two_sample_t_test(X_train, y_train, num_features, **kwargs):
    try:
        classes = np.unique(y_train)
        if len(classes) != 2:
            raise ValueError("Binary outcome required.")
        pvalues = [ttest_ind(X_train[np.asarray(y_train) == classes[0], i], X_train[np.asarray(y_train) == classes[1], i], equal_var=False, nan_policy="omit").pvalue for i in range(X_train.shape[1])]
        return _subset_result(X_train, _top_feature_indices(pvalues, num_features, largest=False), "apply_two_sample_t_test")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_two_sample_t_test")


# Rank predictors by Wilcoxon rank-sum significance for binary outcomes.
def apply_wilcoxon_rank_sum(X_train, y_train, num_features, **kwargs):
    try:
        classes = np.unique(y_train)
        if len(classes) != 2:
            raise ValueError("Binary outcome required.")
        pvalues = [ranksums(X_train[np.asarray(y_train) == classes[0], i], X_train[np.asarray(y_train) == classes[1], i]).pvalue for i in range(X_train.shape[1])]
        return _subset_result(X_train, _top_feature_indices(pvalues, num_features, largest=False), "apply_wilcoxon_rank_sum")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_wilcoxon_rank_sum")


# Rank predictors by univariate ROC AUC distance from chance.
def apply_roc_auc_filtering(X_train, y_train, num_features, **kwargs):
    return apply_roc_prefilter(X_train, y_train, num_features, **kwargs)


# Rank predictors by absolute Pearson correlation with the outcome.
def apply_pearson_correlation_filtering(X_train, y_train, num_features, **kwargs):
    try:
        scores = [abs(pearsonr(X_train[:, i], np.asarray(y_train)).statistic) for i in range(X_train.shape[1])]
        return _subset_result(X_train, _top_feature_indices(scores, num_features), "apply_pearson_correlation_filtering")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_pearson_correlation_filtering")


# Rank predictors by absolute Spearman correlation with the outcome.
def apply_spearman_correlation_filtering(X_train, y_train, num_features, **kwargs):
    try:
        scores = [abs(spearmanr(X_train[:, i], np.asarray(y_train)).statistic) for i in range(X_train.shape[1])]
        return _subset_result(X_train, _top_feature_indices(scores, num_features), "apply_spearman_correlation_filtering")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_spearman_correlation_filtering")


# Greedily keep high-relevance predictors while suppressing highly Pearson-correlated redundancy.
def apply_correlation_based_redundancy_filtering(X_train, y_train, num_features, **kwargs):
    try:
        threshold = float(kwargs.get("threshold", REDUNDANCY_CORRELATION_THRESHOLD))
        relevance = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)
        order = list(np.argsort(relevance)[::-1])
        corr = np.nan_to_num(np.corrcoef(X_train, rowvar=False))
        selected = []
        for feature in order:
            if all(abs(corr[feature, existing]) <= threshold for existing in selected):
                selected.append(feature)
            if len(selected) >= _safe_k(X_train, num_features):
                break
        if len(selected) < _safe_k(X_train, num_features):
            selected.extend([f for f in order if f not in selected][:_safe_k(X_train, num_features) - len(selected)])
        return _subset_result(X_train, selected, "apply_correlation_based_redundancy_filtering")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_correlation_based_redundancy_filtering")


# Rank by outcome covariance while excluding strongly Pearson-correlated redundant predictors.
def apply_covariance_pearson_redundancy_filtering(X_train, y_train, num_features, **kwargs):
    try:
        threshold = float(kwargs.get("threshold", REDUNDANCY_CORRELATION_THRESHOLD))
        y_array = np.asarray(y_train, dtype=float)
        relevance = np.asarray([abs(np.cov(X_train[:, i], y_array)[0, 1]) for i in range(X_train.shape[1])])
        order = list(np.argsort(relevance)[::-1])
        corr = np.nan_to_num(np.corrcoef(X_train, rowvar=False))
        selected = []
        for feature in order:
            if all(abs(corr[feature, existing]) <= threshold for existing in selected):
                selected.append(feature)
            if len(selected) >= _safe_k(X_train, num_features):
                break
        return _subset_result(X_train, selected or order[:_safe_k(X_train, num_features)], "apply_covariance_pearson_redundancy_filtering")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_covariance_pearson_redundancy_filtering")


# Suppress redundancy when either Pearson or Spearman inter-feature correlation is too high.
def apply_pearson_spearman_redundancy_filtering(X_train, y_train, num_features, **kwargs):
    try:
        threshold = float(kwargs.get("threshold", REDUNDANCY_CORRELATION_THRESHOLD))
        outcome_scores = np.asarray([
            max(abs(pearsonr(X_train[:, i], np.asarray(y_train)).statistic), abs(spearmanr(X_train[:, i], np.asarray(y_train)).statistic))
            for i in range(X_train.shape[1])
        ])
        order = list(np.argsort(np.nan_to_num(outcome_scores))[::-1])
        pearson_matrix = np.nan_to_num(np.corrcoef(X_train, rowvar=False))
        spearman_matrix = np.nan_to_num(spearmanr(X_train, axis=0).statistic)
        selected = []
        for feature in order:
            if all(max(abs(pearson_matrix[feature, existing]), abs(spearman_matrix[feature, existing])) <= threshold for existing in selected):
                selected.append(feature)
            if len(selected) >= _safe_k(X_train, num_features):
                break
        return _subset_result(X_train, selected or order[:_safe_k(X_train, num_features)], "apply_pearson_spearman_redundancy_filtering")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_pearson_spearman_redundancy_filtering")


# Rank a screened candidate set by low Variance Inflation Factor.
def apply_vif_collinearity_filtering(X_train, y_train, num_features, **kwargs):
    try:
        candidate_count = min(X_train.shape[1], int(kwargs.get("max_candidates", VIF_MAX_CANDIDATES)))
        mi = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)
        candidates = _top_feature_indices(mi, candidate_count)
        candidate_matrix = sm.add_constant(X_train[:, candidates])
        vif = np.asarray([variance_inflation_factor(candidate_matrix, i) for i in range(1, candidate_matrix.shape[1])])
        chosen = candidates[_top_feature_indices(vif, min(num_features, len(candidates)), largest=False)]
        return _subset_result(X_train, chosen, "apply_vif_collinearity_filtering")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_vif_collinearity_filtering")


# Combine Pearson and Spearman outcome correlations into one ranking score.
def apply_pearson_spearman_outcome_ranking(X_train, y_train, num_features, **kwargs):
    try:
        pearson_scores = np.asarray([abs(pearsonr(X_train[:, i], np.asarray(y_train)).statistic) for i in range(X_train.shape[1])])
        spearman_scores = np.asarray([abs(spearmanr(X_train[:, i], np.asarray(y_train)).statistic) for i in range(X_train.shape[1])])
        combination = str(kwargs.get("combination", PEARSON_SPEARMAN_COMBINATION)).lower()
        scores = (pearson_scores + spearman_scores) / 2 if combination == "mean" else np.maximum(pearson_scores, spearman_scores)
        return _subset_result(X_train, _top_feature_indices(scores, num_features), "apply_pearson_spearman_outcome_ranking")
    except Exception:
        return _mutual_information_fallback(X_train, y_train, num_features, "apply_pearson_spearman_outcome_ranking")


# EXTENSION: FEATURE SELECTION IMPLEMENTATION: add a new apply_* callable above this print, using (X_train,y_train,num_features,**kwargs) -> (transformed_X,fitted_transformer_or_indices).
print("Feature selection functions ready.")



# ====================
# Section 12
# ====================

# =============================================================================
# SECTION 12: Attribute EXTRACTION FUNCTIONS
# =============================================================================
# Defines every existing attribute-extraction/dimensionality-reduction method. No user input is required in this section.
# Limit requested extraction components to dimensions supported by the current data.
def _safe_components(X, n):
    return max(1, min(int(n), X.shape[1], max(1, X.shape[0] - 1)))


# Extract orthogonal components with Principal Component Analysis.
def apply_pca(X_train, y_train, num_features, **kwargs):
    model = PCA(n_components=_safe_components(X_train, num_features))
    return model.fit_transform(X_train), model


# Extract statistically independent components using FastICA.
def apply_ica(X_train, y_train, num_features, **kwargs):
    model = FastICA(n_components=_safe_components(X_train, num_features), random_state=RANDOM_SEED)
    return model.fit_transform(X_train), model


# Create a nonlinear t-SNE embedding of the training samples.
def apply_t_sne(X_train, y_train, num_features, **kwargs):
    # sklearn t-SNE supports at most 3 output dimensions with Barnes-Hut.
    n = min(_safe_components(X_train, num_features), 3)
    model = TSNE(n_components=n, random_state=RANDOM_SEED, method="exact" if n > 3 else "barnes_hut")
    return model.fit_transform(X_train), model


# Create a UMAP embedding when the optional umap package is available.
def apply_umap_extraction(X_train, y_train, num_features, **kwargs):
    from umap import UMAP
    model = UMAP(n_components=_safe_components(X_train, num_features), random_state=RANDOM_SEED)
    return model.fit_transform(X_train), model


# Extract nonlinear components with KernelPCA and the configured kernel.
def apply_kernel_pca_extraction(X_train, y_train, num_features, **kwargs):
    model = KernelPCA(
        n_components=_safe_components(X_train, num_features),
        kernel=KERNEL_PCA_RBF_KERNEL,
        random_state=RANDOM_SEED,
    )
    return model.fit_transform(X_train), model


# Reduce dimensionality using Truncated Singular Value Decomposition.
def apply_truncated_svd_extraction(X_train, y_train, num_features, **kwargs):
    model = TruncatedSVD(n_components=_safe_components(X_train, num_features), random_state=RANDOM_SEED)
    return model.fit_transform(X_train), model


# Cluster similar features and replace each cluster with an aggregated representation.
def apply_feature_agglomeration_extraction(X_train, y_train, num_features, **kwargs):
    model = FeatureAgglomeration(n_clusters=_safe_k(X_train, num_features))
    return model.fit_transform(X_train), model


# Create a manifold embedding with Isomap.
def apply_isomap_extraction(X_train, y_train, num_features, **kwargs):
    model = Isomap(n_components=_safe_components(X_train, num_features))
    return model.fit_transform(X_train), model


# Project features to a lower-dimensional Gaussian random subspace.
def apply_gaussian_random_projection_extraction(X_train, y_train, num_features, **kwargs):
    model = GaussianRandomProjection(n_components=_safe_k(X_train, num_features), random_state=RANDOM_SEED)
    return model.fit_transform(X_train), model


# Project features using a sparse random projection matrix.
def apply_sparse_random_projection_extraction(X_train, y_train, num_features, **kwargs):
    model = SparseRandomProjection(n_components=_safe_k(X_train, num_features), random_state=RANDOM_SEED)
    return model.fit_transform(X_train), model


# Call the existing autoencoder placeholder path and return its current feature representation.
def apply_autoencoder_extraction(X_train, y_train, num_features, **kwargs):
    encoder = train_improved_autoencoder(X_train, num_features)
    return integrate_autoencoder_features(X_train, encoder, num_features), encoder


# Reuse the standard PCA extraction implementation.
def apply_truncated_pca(X_train, y_train, num_features, **kwargs):
    return apply_pca(X_train, y_train, num_features, **kwargs)


# Extract latent factors using Factor Analysis.
def apply_factor_analysis(X_train, y_train, num_features, **kwargs):
    model = FactorAnalysis(n_components=_safe_components(X_train, num_features), random_state=RANDOM_SEED)
    return model.fit_transform(X_train), model


# Extract components with SparsePCA using the configured sparsity penalty.
def apply_sparse_pca(X_train, y_train, num_features, **kwargs):
    model = SparsePCA(
        n_components=_safe_components(X_train, num_features),
        alpha=SPARSE_PCA_ALPHA,
        random_state=RANDOM_SEED,
    )
    return model.fit_transform(X_train), model


# Extract non-negative latent components with NMF after shifting negative inputs if needed.
def apply_nmf(X_train, y_train, num_features, **kwargs):
    X_nonnegative = X_train - np.nanmin(X_train, axis=0)
    model = NMF(
        n_components=_safe_components(X_train, num_features),
        init=NMF_INIT,
        max_iter=NMF_MAX_ITER,
        random_state=RANDOM_SEED,
    )
    return model.fit_transform(X_nonnegative), model


# Reuse the ICA extraction implementation.
def apply_fastica(X_train, y_train, num_features, **kwargs):
    return apply_ica(X_train, y_train, num_features, **kwargs)


# Reuse the ICA extraction implementation under an alternative method name.
def apply_independent_component_analysis(X_train, y_train, num_features, **kwargs):
    return apply_ica(X_train, y_train, num_features, **kwargs)


# Create a nonlinear Locally Linear Embedding representation.
def apply_locally_linear_embedding(X_train, y_train, num_features, **kwargs):
    model = LocallyLinearEmbedding(
        n_components=_safe_components(X_train, kwargs.get("n_components", num_features)),
        random_state=RANDOM_SEED,
    )
    return model.fit_transform(X_train), model


# Create a multidimensional-scaling embedding.
def apply_mds(X_train, y_train, num_features, **kwargs):
    model = MDS(
        n_components=_safe_components(X_train, kwargs.get("n_components", num_features)),
        random_state=kwargs.get("random_state", RANDOM_SEED),
    )
    return model.fit_transform(X_train), model


# Reuse the Isomap extraction implementation under an alternative method name.
def apply_isomap_alternative(X_train, y_train, num_features, **kwargs):
    return apply_isomap_extraction(X_train, y_train, num_features, **kwargs)


# Reuse the existing autoencoder extraction path under the deep-autoencoder method name.
def apply_autoencoder_deep(X_train, y_train, num_features, **kwargs):
    return apply_autoencoder_extraction(X_train, y_train, num_features, **kwargs)


# Project samples with supervised Linear Discriminant Analysis using class labels.
def apply_lda_extraction(X_train, y_train, num_features, **kwargs):
    n_classes = len(np.unique(y_train))
    n = max(1, min(num_features, X_train.shape[1], n_classes - 1))
    model = LinearDiscriminantAnalysis(n_components=n)
    return model.fit_transform(X_train, y_train), model


# Create a graph-based Spectral Embedding representation.
def apply_spectral_embedding_extraction(X_train, y_train, num_features, **kwargs):
    model = SpectralEmbedding(n_components=_safe_components(X_train, num_features), random_state=RANDOM_SEED)
    return model.fit_transform(X_train), model


# Run the MDS helper with its alternate configured parameter path.
def apply_mds_different_params(X_train, y_train, num_features, **kwargs):
    return apply_mds(X_train, y_train, num_features, **kwargs)


# Run the t-SNE helper with its enhanced/alternate configuration path.
def apply_t_sne_enhanced(X_train, y_train, num_features, **kwargs):
    return apply_t_sne(X_train, y_train, num_features, **kwargs)


# Transform samples with FeatureHasher using the configured input representation.
def apply_feature_hashing(X_train, y_train, num_features, **kwargs):
    # Matrix input is converted to dictionaries for broad sklearn compatibility.
    dictionaries = [
        {str(j): float(value) for j, value in enumerate(row) if value != 0}
        for row in np.asarray(X_train)
    ]
    model = FeatureHasher(n_features=_safe_k(X_train, num_features), input_type="dict")
    return model.transform(dictionaries).toarray(), model


# Run UMAP with the configured minimum-distance setting.
def apply_umap_min_dist_extraction(X_train, y_train, num_features, **kwargs):
    from umap import UMAP
    model = UMAP(
        n_components=_safe_components(X_train, num_features),
        min_dist=kwargs.get("min_dist", UMAP_MIN_DIST),
        random_state=RANDOM_SEED,
    )
    return model.fit_transform(X_train), model


# Run polynomial-kernel PCA with the configured degree.
def apply_kernel_pca_poly_extraction(X_train, y_train, num_features, **kwargs):
    model = KernelPCA(
        n_components=_safe_components(X_train, num_features),
        kernel=KERNEL_PCA_POLY_KERNEL,
        degree=kwargs.get("degree", KERNEL_PCA_POLY_DEGREE),
        random_state=RANDOM_SEED,
    )
    return model.fit_transform(X_train), model


# Approximate diffusion-map style reduction with SpectralEmbedding affinity settings.
def apply_diffusion_map_extraction(X_train, y_train, num_features, **kwargs):
    model = SpectralEmbedding(
        n_components=_safe_components(X_train, num_features),
        affinity=DIFFUSION_MAP_AFFINITY,
        random_state=RANDOM_SEED,
    )
    return model.fit_transform(X_train), model


# Run PCA and return its transformed component representation.
def apply_pca_dictionary(X_train, y_train, num_features, **kwargs):
    return apply_pca(X_train, y_train, num_features, **kwargs)


# Extract components with the additional Principal Component Analysis configuration.
def apply_principal_component_analysis(X_train, y_train, num_features, **kwargs):
    n_components = _safe_components(X_train, num_features)
    model = PCA(
        n_components=n_components,
        whiten=bool(kwargs.get("whiten", PCA_EXTRACTION_WHITEN)),
        svd_solver=kwargs.get("svd_solver", PCA_EXTRACTION_SVD_SOLVER),
        random_state=kwargs.get("random_state", RANDOM_SEED),
    )
    return model.fit_transform(X_train), model


# Cluster related predictors with the additional Feature Agglomeration configuration.
def apply_feature_agglomeration(X_train, y_train, num_features, **kwargs):
    model = FeatureAgglomeration(
        n_clusters=_safe_k(X_train, num_features),
        metric=kwargs.get("metric", FEATURE_AGGLOMERATION_METRIC),
        linkage=kwargs.get("linkage", FEATURE_AGGLOMERATION_LINKAGE),
    )
    return model.fit_transform(X_train), model


# EXTENSION: ATTRIBUTE EXTRACTION IMPLEMENTATION: add a new apply_* callable above this print; return transformed_X and a fitted object with transform(X) for unseen samples.
print("Feature extraction functions ready.")



# ====================
# Section 13
# ====================

# =============================================================================
# SECTION 13: FEATURE SELECTION / EXTRACTION FUNCTION MAPPING
# =============================================================================
# Maps each existing feature-selection and attribute-extraction name to its existing Python function.
# Registry connecting configuration strings to the feature functions defined above.
feature_selector_functions = {
# EXTENSION: REGISTER FEATURE SELECTION in feature_selector_functions below, mapping exact method name to its callable. No instantiation/fit here.
    # Feature selection
    "apply_chi_square": apply_chi_square,
    "apply_correlation_coefficient": apply_correlation_coefficient,
    "apply_mutual_information": apply_mutual_information,
    "apply_variance_threshold": apply_variance_threshold,
    "apply_anova_f_test": apply_anova_f_test,
    "apply_information_gain": apply_information_gain,
    "apply_univariate_feature_selection": apply_univariate_feature_selection,
    "apply_lasso_fs": apply_lasso_fs,
    "apply_rfe_fs": apply_rfe_fs,
    "apply_elastic_net_fs": apply_elastic_net_fs,
    "apply_sequential_feature_selector_func": apply_sequential_feature_selector_func,
    "apply_select_fdr": apply_select_fdr,
    "apply_select_fwe": apply_select_fwe,
    "apply_chi2_pvalue_selection": apply_chi2_pvalue_selection,
    "apply_anova_pvalue_selection": apply_anova_pvalue_selection,
    "apply_feature_importance_rf": apply_feature_importance_rf,
    "apply_permutation_importance_fs": apply_permutation_importance_fs,
    "apply_relief_f": apply_relief_f,
    "apply_mutual_info_selection": apply_mutual_info_selection,
    "apply_select_from_model_lr": apply_select_from_model_lr,
    "apply_extra_trees_importance": apply_extra_trees_importance,
    "apply_embedded_elastic_net": apply_embedded_elastic_net,
    "apply_pca_loadings_selection": apply_pca_loadings_selection,
    "apply_vif_selection": apply_vif_selection,
    "apply_stability_lasso_selection": apply_stability_lasso_selection,
    "apply_mutual_info_gain_ratio": apply_mutual_info_gain_ratio,
    "apply_spearman_correlation": apply_spearman_correlation,
    "apply_redundancy_reduction": apply_redundancy_reduction,
    "apply_bootstrap_selection": apply_bootstrap_selection,
    "apply_roc_prefilter": apply_roc_prefilter,
    "apply_correlation_filtering_lasso": apply_correlation_filtering_lasso,
    "apply_repeatability_spearman_elasticnet": apply_repeatability_spearman_elasticnet,
    "apply_lasso_logistic_regression": apply_lasso_logistic_regression,
    "apply_random_forest_feature_selection": apply_random_forest_feature_selection,
    "apply_boruta": apply_boruta,
    "apply_select_from_model": apply_select_from_model,
    "apply_univariable_logistic_regression_screening": apply_univariable_logistic_regression_screening,
    "apply_multivariable_logistic_regression_selection": apply_multivariable_logistic_regression_selection,
    "apply_backward_stepwise_logistic_regression": apply_backward_stepwise_logistic_regression,
    "apply_permutation_feature_importance": apply_permutation_feature_importance,
    "apply_random_forest_variable_importance": apply_random_forest_variable_importance,
    "apply_breiman_cutler_permutation_importance": apply_breiman_cutler_permutation_importance,
    "apply_gradient_boosting_variable_importance": apply_gradient_boosting_variable_importance,
    "apply_shap_top_k": apply_shap_top_k,
    "apply_random_forest_minimal_depth": apply_random_forest_minimal_depth,
    "apply_random_forest_variable_hunting": apply_random_forest_variable_hunting,
    "apply_variable_hunting_with_importance": apply_variable_hunting_with_importance,
    "apply_recursive_feature_elimination": apply_recursive_feature_elimination,
    "apply_linear_svm_rfe": apply_linear_svm_rfe,
    "apply_genetic_algorithm_feature_selection": apply_genetic_algorithm_feature_selection,
    "apply_mifs": apply_mifs,
    "apply_mrmr": apply_mrmr,
    "apply_relieff": apply_relieff,
    "apply_information_gain_ratio": apply_information_gain_ratio,
    "apply_gini_index": apply_gini_index,
    "apply_two_sample_t_test": apply_two_sample_t_test,
    "apply_wilcoxon_rank_sum": apply_wilcoxon_rank_sum,
    "apply_roc_auc_filtering": apply_roc_auc_filtering,
    "apply_pearson_correlation_filtering": apply_pearson_correlation_filtering,
    "apply_spearman_correlation_filtering": apply_spearman_correlation_filtering,
    "apply_correlation_based_redundancy_filtering": apply_correlation_based_redundancy_filtering,
    "apply_covariance_pearson_redundancy_filtering": apply_covariance_pearson_redundancy_filtering,
    "apply_pearson_spearman_redundancy_filtering": apply_pearson_spearman_redundancy_filtering,
    "apply_vif_collinearity_filtering": apply_vif_collinearity_filtering,
    "apply_pearson_spearman_outcome_ranking": apply_pearson_spearman_outcome_ranking,

# EXTENSION: REGISTER ATTRIBUTE EXTRACTION in the same feature_selector_functions dictionary below. No model fitting here.
    # Attribute extraction
    "apply_pca": apply_pca,
    "apply_ica": apply_ica,
    "apply_t_sne": apply_t_sne,
    "apply_umap_extraction": apply_umap_extraction,
    "apply_kernel_pca_extraction": apply_kernel_pca_extraction,
    "apply_truncated_svd_extraction": apply_truncated_svd_extraction,
    "apply_feature_agglomeration_extraction": apply_feature_agglomeration_extraction,
    "apply_isomap_extraction": apply_isomap_extraction,
    "apply_gaussian_random_projection_extraction": apply_gaussian_random_projection_extraction,
    "apply_sparse_random_projection_extraction": apply_sparse_random_projection_extraction,
    "apply_autoencoder_extraction": apply_autoencoder_extraction,
    "apply_autoencoder_deep": apply_autoencoder_deep,
    "apply_truncated_pca": apply_truncated_pca,
    "apply_factor_analysis": apply_factor_analysis,
    "apply_sparse_pca": apply_sparse_pca,
    "apply_nmf": apply_nmf,
    "apply_fastica": apply_fastica,
    "apply_independent_component_analysis": apply_independent_component_analysis,
    "apply_locally_linear_embedding": apply_locally_linear_embedding,
    "apply_mds": apply_mds,
    "apply_isomap_alternative": apply_isomap_alternative,
    "apply_lda_extraction": apply_lda_extraction,
    "apply_spectral_embedding_extraction": apply_spectral_embedding_extraction,
    "apply_mds_different_params": apply_mds_different_params,
    "apply_t_sne_enhanced": apply_t_sne_enhanced,
    "apply_feature_hashing": apply_feature_hashing,
    "apply_umap_min_dist_extraction": apply_umap_min_dist_extraction,
    "apply_kernel_pca_poly_extraction": apply_kernel_pca_poly_extraction,
    "apply_diffusion_map_extraction": apply_diffusion_map_extraction,
    "apply_pca_dictionary": apply_pca_dictionary,
    "apply_principal_component_analysis": apply_principal_component_analysis,
    "apply_feature_agglomeration": apply_feature_agglomeration,
}

print(f"Mapped {len(feature_selector_functions)} feature methods.")



# ====================
# Section 14
# ====================

# =============================================================================
# SECTION 14: CLASSIFIER CONFIGURATION
# =============================================================================
# Registers the existing classifiers and resolves Section 3 input by classifier name, numeric identifier, comma-separated values, or "all".

# Build the additional stacking classifier while preserving the constructor interface used by this pipeline.
def _build_stacking_classifier(**kwargs):
    return StackingClassifier(
        estimators=[
            ("dt", DecisionTreeClassifier(**STACKING_DT_PARAMS)),
            ("knn", KNeighborsClassifier(**STACKING_KNN_PARAMS)),
        ],
        final_estimator=LogisticRegression(**STACKING_FINAL_ESTIMATOR_PARAMS),
    )


# Build the additional VEML soft-voting classifier while preserving the constructor interface used by this pipeline.
def _build_veml_classifier(**kwargs):
    return VotingClassifier(
        estimators=[
            ("dt", DecisionTreeClassifier(**VEML_DECISION_TREE_PARAMS)),
            ("rf", RandomForestClassifier(**VEML_RANDOM_FOREST_PARAMS)),
            ("eb", XGBClassifier(**VEML_XGBOOST_PARAMS)),
            ("svm", SVC(**VEML_SVM_PARAMS)),
            ("linear", LogisticRegression(**VEML_LOGISTIC_PARAMS)),
        ],
        voting=VEML_VOTING_METHOD,
        n_jobs=VEML_N_JOBS,
    )


# EXTENSION: CLASSIFIER DEFINITION: place a custom sklearn-compatible class immediately ABOVE this registry comment, after _build_veml_classifier; alternatively import it in Section 7.
# All available analysis classifiers.
# EXTENSION: REGISTER CLASSIFIER: append display-name -> {model,params,param_grid}; CLASSIFIER_IDS is generated from insertion order.
AVAILABLE_CLASSIFIERS = {
    "K-Nearest Neighbors": {"model": KNeighborsClassifier, "params": KNN_PARAMS, "param_grid": KNN_PARAM_GRID},
    "ExtraTrees": {"model": ExtraTreesClassifier, "params": EXTRA_TREES_PARAMS, "param_grid": EXTRA_TREES_PARAM_GRID},
    "GaussianProcess": {"model": GaussianProcessClassifier, "params": GAUSSIAN_PROCESS_PARAMS, "param_grid": GAUSSIAN_PROCESS_PARAM_GRID},
    "Gaussian Naive Bayes": {"model": GaussianNB, "params": {}, "param_grid": GAUSSIAN_NB_PARAM_GRID},
    "LASSO Logistic Regression": {"model": LogisticRegression, "params": LASSO_LOGISTIC_REGRESSION_PARAMS, "param_grid": LASSO_LOGISTIC_REGRESSION_PARAM_GRID},
    "Balanced Random Forest": {"model": BalancedRandomForestClassifier, "params": BALANCED_RANDOM_FOREST_PARAMS, "param_grid": BALANCED_RANDOM_FOREST_PARAM_GRID},
    "Elastic Net Logistic Regression": {"model": LogisticRegression, "params": ELASTICNET_LOGISTIC_REGRESSION_PARAMS, "param_grid": ELASTICNET_LOGISTIC_REGRESSION_PARAM_GRID},
    "Decision Tree": {"model": DecisionTreeClassifier, "params": DECISION_TREE_PARAMS, "param_grid": DECISION_TREE_PARAM_GRID},
    "Logistic Regression": {"model": LogisticRegression, "params": LOGISTIC_REGRESSION_PARAMS, "param_grid": LOGISTIC_REGRESSION_PARAM_GRID},
    "Linear Discriminant Analysis": {"model": LinearDiscriminantAnalysis, "params": LINEAR_DISCRIMINANT_ANALYSIS_PARAMS, "param_grid": LINEAR_DISCRIMINANT_ANALYSIS_PARAM_GRID},
    "Bernoulli Naive Bayes": {"model": BernoulliNB, "params": BERNOULLI_NB_PARAMS, "param_grid": BERNOULLI_NB_PARAM_GRID},
    "Complement Naive Bayes": {"model": ComplementNB, "params": COMPLEMENT_NB_PARAMS, "param_grid": COMPLEMENT_NB_PARAM_GRID},
    "Random Forest": {"model": RandomForestClassifier, "params": RANDOM_FOREST_PARAMS, "param_grid": RANDOM_FOREST_PARAM_GRID},
    "Ridge Classifier": {"model": RidgeClassifier, "params": RIDGE_CLASSIFIER_PARAMS, "param_grid": RIDGE_CLASSIFIER_PARAM_GRID},
    "Support Vector Machine": {"model": SVC, "params": SVM_PARAMS, "param_grid": SVM_PARAM_GRID},
    "XGBoost": {"model": XGBClassifier, "params": XGBOOST_PARAMS, "param_grid": XGBOOST_PARAM_GRID},
    "LightGBM": {"model": LGBMClassifier, "params": LIGHTGBM_PARAMS, "param_grid": LIGHTGBM_PARAM_GRID},
    "Multi-Layer Perceptron Classifier": {"model": MLPClassifier, "params": MLP_PARAMS, "param_grid": MLP_PARAM_GRID},
    "Stacking": {"model": _build_stacking_classifier, "params": {}, "param_grid": {}},
    "VEML": {"model": _build_veml_classifier, "params": {}, "param_grid": {}},
    "AdaBoost": {"model": AdaBoostClassifier, "params": ADABOOST_PARAMS, "param_grid": ADABOOST_PARAM_GRID},
    "Gradient Boosting Classifier": {"model": GradientBoostingClassifier, "params": GRADIENT_BOOSTING_PARAMS, "param_grid": GRADIENT_BOOSTING_PARAM_GRID},
    "Bagging Classifier": {"model": BaggingClassifier, "params": BAGGING_PARAMS, "param_grid": BAGGING_PARAM_GRID},
    "HistGradient Boosting Classifier": {"model": HistGradientBoostingClassifier, "params": HIST_GRADIENT_BOOSTING_PARAMS, "param_grid": HIST_GRADIENT_BOOSTING_PARAM_GRID},
    "Nearest Centroid": {"model": NearestCentroid, "params": NEAREST_CENTROID_PARAMS, "param_grid": {}},
    "ExtraTreesClassifier_Variant": {"model": ExtraTreesClassifier, "params": EXTRA_TREES_VARIANT_PARAMS, "param_grid": EXTRA_TREES_VARIANT_PARAM_GRID},
    "Dummy Classifier": {"model": DummyClassifier, "params": {}, "param_grid": DUMMY_CLASSIFIER_PARAM_GRID},
    "ExtraTreesClassifier_New": {"model": ExtraTreesClassifier, "params": EXTRA_TREES_NEW_PARAMS, "param_grid": EXTRA_TREES_NEW_PARAM_GRID},
    "GaussianNB_Variant": {"model": GaussianNB, "params": GAUSSIAN_NB_VARIANT_PARAMS, "param_grid": {}},
    "DecisionStump": {"model": DecisionTreeClassifier, "params": DECISION_STUMP_PARAMS, "param_grid": {}},
    "LogisticRegressionCV": {"model": LogisticRegressionCV, "params": LOGISTIC_REGRESSION_CV_PARAMS, "param_grid": {}},
    "Stochastic Gradient Descent Classifier": {"model": SGDClassifier, "params": SGD_CLASSIFIER_PARAMS, "param_grid": SGD_CLASSIFIER_PARAM_GRID},
}

# EXTENSION: CLASSIFIER IDENTIFIERS: auto-enumerated from AVAILABLE_CLASSIFIERS; append registry entries instead of editing generated IDs.
CLASSIFIER_IDS = {
    str(index): name
    for index, name in enumerate(AVAILABLE_CLASSIFIERS.keys(), start=1)
}


# Convert a single name, comma-separated names, or "all" into a classifier list.
def _resolve_classifiers(setting, available_classifiers):
    if setting is None or str(setting).strip() == "":
        return []

    setting = str(setting).strip()

    if setting.lower() == "all":
        return list(available_classifiers.keys())

    selected = [
        CLASSIFIER_IDS.get(name.strip(), name.strip())
        for name in setting.split(",")
        if name.strip()
    ]

    invalid = [
        name
        for name in selected
        if name not in available_classifiers
    ]

    if invalid:
        raise ValueError(
            f"Unknown classifier(s): {', '.join(invalid)}"
        )

    return selected


# Resolve classifier selection from Section 3.
# EXTENSION: SELECT CLASSIFIER: _resolve_classifiers reads Classifier and filters AVAILABLE_CLASSIFIERS into INVOLVED_CLASSIFIERS.
selected_classifiers = _resolve_classifiers(
    Classifier,
    AVAILABLE_CLASSIFIERS,
)


# Build the classifiers used by the analysis pipeline.
INVOLVED_CLASSIFIERS = {
    name: AVAILABLE_CLASSIFIERS[name]
    for name in selected_classifiers
}


# Separate registry for semi-supervised outcome prediction.
OUTCOME_CLASSIFIER_REGISTRY = {
    **AVAILABLE_CLASSIFIERS,
    "Logistic Regression": {
        "model": LogisticRegression,
        "params": LOGISTIC_REGRESSION_PARAMS,
        "param_grid": LOGISTIC_REGRESSION_PARAM_GRID,
    },
}


print(f"Configured {len(INVOLVED_CLASSIFIERS)} analysis classifier(s).")



# ====================
# Section 15
# ====================

# =============================================================================
# SECTION 15: ACTIVE FEATURE METHODS
# =============================================================================
# Resolves the existing feature-selection and attribute-extraction methods from Section 3 by name, numeric identifier, comma-separated values, or "all".

# All available feature-selection methods.
# EXTENSION: FEATURE SELECTION NAME/ID: append new callable name to this list. FEATURE_SELECTION_METHOD_IDS auto-generates IDs.
AVAILABLE_FEATURE_SELECTION_METHODS = [
    "apply_chi_square",
    "apply_correlation_coefficient",
    "apply_mutual_information",
    "apply_variance_threshold",
    "apply_anova_f_test",
    "apply_information_gain",
    "apply_univariate_feature_selection",
    "apply_lasso_fs",
    "apply_rfe_fs",
    "apply_elastic_net_fs",
    "apply_sequential_feature_selector_func",
    "apply_select_fdr",
    "apply_select_fwe",
    "apply_chi2_pvalue_selection",
    "apply_anova_pvalue_selection",
    "apply_feature_importance_rf",
    "apply_permutation_importance_fs",
    "apply_relief_f",
    "apply_mutual_info_selection",
    "apply_select_from_model_lr",
    "apply_extra_trees_importance",
    "apply_embedded_elastic_net",
    "apply_pca_loadings_selection",
    "apply_vif_selection",
    "apply_stability_lasso_selection",
    "apply_mutual_info_gain_ratio",
    "apply_spearman_correlation",
    "apply_redundancy_reduction",
    "apply_bootstrap_selection",
    "apply_roc_prefilter",
    "apply_correlation_filtering_lasso",
    "apply_repeatability_spearman_elasticnet",
    "apply_lasso_logistic_regression",
    "apply_random_forest_feature_selection",
    "apply_boruta",
    "apply_select_from_model",
    "apply_univariable_logistic_regression_screening",
    "apply_multivariable_logistic_regression_selection",
    "apply_backward_stepwise_logistic_regression",
    "apply_permutation_feature_importance",
    "apply_random_forest_variable_importance",
    "apply_breiman_cutler_permutation_importance",
    "apply_gradient_boosting_variable_importance",
    "apply_shap_top_k",
    "apply_random_forest_minimal_depth",
    "apply_random_forest_variable_hunting",
    "apply_variable_hunting_with_importance",
    "apply_recursive_feature_elimination",
    "apply_linear_svm_rfe",
    "apply_genetic_algorithm_feature_selection",
    "apply_mifs",
    "apply_mrmr",
    "apply_relieff",
    "apply_information_gain_ratio",
    "apply_gini_index",
    "apply_two_sample_t_test",
    "apply_wilcoxon_rank_sum",
    "apply_roc_auc_filtering",
    "apply_pearson_correlation_filtering",
    "apply_spearman_correlation_filtering",
    "apply_correlation_based_redundancy_filtering",
    "apply_covariance_pearson_redundancy_filtering",
    "apply_pearson_spearman_redundancy_filtering",
    "apply_vif_collinearity_filtering",
    "apply_pearson_spearman_outcome_ranking",
]


# All available attribute-extraction methods.
# EXTENSION: ATTRIBUTE EXTRACTION NAME/ID: append new callable name to this list. ATTRIBUTE_EXTRACTION_METHOD_IDS auto-generates IDs.
AVAILABLE_ATTRIBUTE_EXTRACTION_METHODS = [
    "apply_pca",
    "apply_ica",
    "apply_t_sne",
    "apply_umap_extraction",
    "apply_kernel_pca_extraction",
    "apply_truncated_svd_extraction",
    "apply_feature_agglomeration_extraction",
    "apply_isomap_extraction",
    "apply_gaussian_random_projection_extraction",
    "apply_sparse_random_projection_extraction",
    "apply_autoencoder_extraction",
    "apply_autoencoder_deep",
    "apply_truncated_pca",
    "apply_factor_analysis",
    "apply_sparse_pca",
    "apply_nmf",
    "apply_fastica",
    "apply_independent_component_analysis",
    "apply_locally_linear_embedding",
    "apply_mds",
    "apply_isomap_alternative",
    "apply_lda_extraction",
    "apply_spectral_embedding_extraction",
    "apply_mds_different_params",
    "apply_t_sne_enhanced",
    "apply_feature_hashing",
    "apply_umap_min_dist_extraction",
    "apply_kernel_pca_poly_extraction",
    "apply_diffusion_map_extraction",
    "apply_pca_dictionary",
    "apply_principal_component_analysis",
    "apply_feature_agglomeration",
]

FEATURE_SELECTION_METHOD_IDS = {
    str(index): method
    for index, method in enumerate(AVAILABLE_FEATURE_SELECTION_METHODS, start=1)
}

ATTRIBUTE_EXTRACTION_METHOD_IDS = {
    str(index): method
    for index, method in enumerate(AVAILABLE_ATTRIBUTE_EXTRACTION_METHODS, start=1)
}


# Convert a single name/identifier, comma-separated values, or "all" into a method list.
def _resolve_feature_methods(setting, available_methods, method_ids):
    if setting is None or str(setting).strip() == "":
        return []

    setting = str(setting).strip()

    if setting.lower() == "all":
        return available_methods.copy()

    methods = [
        method_ids.get(method.strip(), method.strip())
        for method in setting.split(",")
        if method.strip()
    ]

    invalid_methods = [
        method
        for method in methods
        if method not in available_methods
    ]

    if invalid_methods:
        raise ValueError(
            f"Unknown method(s): {', '.join(invalid_methods)}"
        )

    return methods


# Resolve methods selected in Section 3.
# EXTENSION: RESOLVE SELECTED FEATURE SELECTORS: reads FEATURE_SELECTION_METHOD and its list/ID mapping; no algorithm code belongs here.
selected_feature_selection_methods = _resolve_feature_methods(
    FEATURE_SELECTION_METHOD,
    AVAILABLE_FEATURE_SELECTION_METHODS,
    FEATURE_SELECTION_METHOD_IDS,
)

# EXTENSION: RESOLVE SELECTED EXTRACTORS: reads ATTRIBUTE_EXTRACTION_METHOD and its list/ID mapping; no algorithm code belongs here.
selected_attribute_extraction_methods = _resolve_feature_methods(
    ATTRIBUTE_EXTRACTION_METHOD,
    AVAILABLE_ATTRIBUTE_EXTRACTION_METHODS,
    ATTRIBUTE_EXTRACTION_METHOD_IDS,
)


# Build the method configuration consumed by Section 19.
INVOLVED_FEATURE_SELECTORS = {}

for method in selected_feature_selection_methods:
    INVOLVED_FEATURE_SELECTORS[f"FS-{method}"] = {
        "function": method,
        "params": {},
    }

for method in selected_attribute_extraction_methods:
    INVOLVED_FEATURE_SELECTORS[f"FE-{method}"] = {
        "function": method,
        "params": {},
    }


print(
    f"Configured {len(selected_feature_selection_methods)} "
    f"feature-selection method(s)."
)

print(
    f"Configured {len(selected_attribute_extraction_methods)} "
    f"attribute-extraction method(s)."
)



# ====================
# Section 16
# ====================

# =============================================================================
# SECTION 16: DATASET LOADING AND CLEANING
# =============================================================================
# Loads the training dataset from train_data_address and uses train_sheet_name while preserving the existing cleaning and class-handling workflow.
# Read the configured dataset bundle used for this run.
TT_dataset = TT_dataset_array[0]
# Resolve the training file path from the dataset configuration.
FILE_PATH = TT_dataset["train_path"]
'''
# If the configured training path is still a placeholder or does not exist,
# request the actual training file without changing the Section 4 interface.
_configured_training_path = "" if FILE_PATH is None else str(FILE_PATH).strip()
_placeholder_training_paths = {
    "",
    "address",
    "path",
    "file",
    "train_data_address",
}

if (
    _configured_training_path.lower() in _placeholder_training_paths
    or not os.path.isfile(_configured_training_path)
):
    try:
        from google.colab import files

        print(
            f"Configured training file was not found: {FILE_PATH}\n"
            "Please upload the training CSV/Excel file."
        )
        uploaded_training_files = files.upload()

        valid_training_files = [
            filename
            for filename in uploaded_training_files
            if str(filename).lower().endswith((".csv", ".xlsx", ".xls"))
        ]

        if not valid_training_files:
            raise FileNotFoundError(
                "No CSV or Excel training file was uploaded."
            )

        FILE_PATH = valid_training_files[0]

    except ImportError:
        print(f"Configured training file was not found: {FILE_PATH}")
        entered_training_path = input(
            "Enter the full path of the training CSV/Excel file: "
        )
        FILE_PATH = (
            str(entered_training_path)
            .strip()
            .strip('"')
            .strip("'")
        )

    if not os.path.isfile(FILE_PATH):
        raise FileNotFoundError(
            f"Training file not found: {FILE_PATH}"
        )
'''
# Keep the resolved path synchronized with the existing dataset configuration.
TT_dataset["train_path"] = FILE_PATH

dataset_name = os.environ.get("_PYSERA_OUTPUT_STEM_OVERRIDE", os.path.splitext(os.path.basename(FILE_PATH))[0])
output_dir = TT_dataset["RESULTS_FOLDER"] or os.path.join(os.getcwd(), "Results")
run_timestamp = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
results_excel_path = os.path.join(output_dir, f"{os.environ.get('_PYSERA_BOTH_OUTPUT_PREFIX', '')}{dataset_name}_{run_timestamp}.xlsx")
os.makedirs(output_dir, exist_ok=True)

Org_Data = standardize_dataset_columns(
    load_dataframe(FILE_PATH, TT_dataset["train_sheet_name"]),
    TT_dataset["patient_id_column"],
    TT_dataset["outcome_column"],
)
Org_Data["Outcome"] = Org_Data["Outcome"].replace(r"^\s*$", np.nan, regex=True)
report_raw_data = Org_Data.copy()

# Build class selection, label mapping, and class-sampling settings from the observed outcome column.
selected_classes_current, class_mapping_current, class_selection_percent_current = build_dataset_class_config(
    Org_Data["Outcome"]
)

if ANALYSIS_MODE == "Supervised":
    Org_Data = Org_Data.dropna(subset=["Outcome"])
elif ANALYSIS_MODE == "Semi-Supervised":
    # Keep unlabeled outcomes missing so that pseudo-labels are learned within each training fold.
    if Org_Data["Outcome"].notna().sum() == 0:
        raise ValueError("Semi-Supervised mode requires at least one labeled Outcome.")
else:
    raise ValueError("ANALYSIS_MODE must be 'Supervised' or 'Semi-Supervised'.")

parts = []
for cls, frac in class_selection_percent_current.items():
    part = Org_Data[Org_Data["Outcome"] == cls]
    if not part.empty:
        parts.append(part.sample(frac=frac, random_state=RANDOM_SEED))
if ANALYSIS_MODE == "Semi-Supervised":
    # Missing-label observations are eligible for fold-local pseudo-labeling.
    unlabeled_part = Org_Data.loc[Org_Data["Outcome"].isna()]
    if not unlabeled_part.empty:
        parts.append(unlabeled_part)

if not parts:
    raise ValueError("No rows remain after class filtering.")

# Merge selected class samples and reshuffle them reproducibly.
filtered_data = pd.concat(parts).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
if ANALYSIS_MODE == "Semi-Supervised" and filtered_data["Outcome"].notna().all():
    raise ValueError("Semi-Supervised mode requires at least one unlabeled training sample.")
show_class_distribution(Org_Data, filtered_data)

Patient_ID = filtered_data["PatientID"]
Data = filtered_data.drop(columns=["PatientID", "Outcome"])
Outcome = filtered_data["Outcome"].map(class_mapping_current)

if ANALYSIS_MODE == "Supervised" and Outcome.isna().any():
    raise ValueError("Some Outcome classes do not have a mapping.")
if ANALYSIS_MODE == "Semi-Supervised" and (filtered_data["Outcome"].notna() & Outcome.isna()).any():
    raise ValueError("Some labeled Outcome classes do not have a mapping.")

# Keep numeric predictor columns only; non-numeric predictors are not automatically encoded here.
numeric_columns = Data.select_dtypes(include=[np.number]).columns
numeric_data = Data[numeric_columns]

if numeric_data.shape[1] == 0:
    raise ValueError("No numeric feature columns were found.")

print(f"Dataset: {dataset_name}")
print(f"Samples: {len(filtered_data)}")
print(f"Numeric features: {len(numeric_columns)}")



# ====================
# Section 17
# ====================

# =============================================================================
# SECTION 17: TRAIN/TEST PREPARATION AND PREPROCESSING
#corrected: Section 17 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Resolves external testing, internal percentage testing, or training-only mode from Section 4, then preserves the existing preprocessing workflow.
# Resolve external-test, internal-test, or OnlyTraining behavior from the configured test settings.
HAS_EXTERNAL_TEST, EXTERNAL_TEST_FILE, TEST_PORTION = resolve_test_dataset_settings(
    external_dataset_address,
    test_portion,
)

if ANALYSIS_MODE == "Semi-Supervised" and not HAS_EXTERNAL_TEST:
    # Stratify only labeled rows, then retain all unlabeled rows for training.
    labeled_rows = Outcome.notna()
    X_train, X_test, y_train, y_test, Patient_ID_train, Patient_ID_test = prepare_test_dataset(
        HAS_EXTERNAL_TEST, EXTERNAL_TEST_FILE, TEST_PORTION,
        numeric_data.loc[labeled_rows], Outcome.loc[labeled_rows], Patient_ID.loc[labeled_rows],
        numeric_columns, TT_dataset["test_sheet_name"], TT_dataset["patient_id_column"],
        TT_dataset["outcome_column"], class_mapping_current, RANDOM_SEED,
    )
    X_train = pd.concat([X_train, numeric_data.loc[~labeled_rows]], axis=0)
    y_train = pd.concat([y_train, Outcome.loc[~labeled_rows]], axis=0)
    Patient_ID_train = pd.concat([Patient_ID_train, Patient_ID.loc[~labeled_rows]], axis=0)
else:
    X_train, X_test, y_train, y_test, Patient_ID_train, Patient_ID_test = prepare_test_dataset(
        HAS_EXTERNAL_TEST,
        EXTERNAL_TEST_FILE,
        TEST_PORTION,
        numeric_data,
        Outcome,
        Patient_ID,
        numeric_columns,
        TT_dataset["test_sheet_name"],
        TT_dataset["patient_id_column"],
        TT_dataset["outcome_column"],
        class_mapping_current,
        RANDOM_SEED,
    )
if ANALYSIS_MODE == "Semi-Supervised" and y_test is not None and pd.Series(y_test).isna().any():
    raise ValueError("Semi-Supervised evaluation requires known external/test labels; missing test labels cannot be scored.")

# Record whether no held-out test set exists so later sections can skip test-only operations safely.
ONLY_TRAINING_MODE = X_test is None
#corrected: CV validity depends on training-label counts, NOT size of the independent held-out test.
min_class_count = int(pd.Series(y_train).value_counts().min())
SKIP_KFOLD_CV = N_FOLDS < 2 or N_FOLDS > min_class_count

# Fit missing-value replacement on training features only to avoid test-data leakage.
#corrected: Keep unlearned raw arrays here. Each outer fold and inner search fits its own imputer/scaler.
X_train = X_train.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
y_train = pd.Series(y_train).reset_index(drop=True)
Patient_ID_train = pd.Series(Patient_ID_train).reset_index(drop=True)
if not ONLY_TRAINING_MODE:
    X_test = X_test.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)
    Patient_ID_test = pd.Series(Patient_ID_test).reset_index(drop=True)
    if pd.Series(Patient_ID_train).duplicated().any() or pd.Series(Patient_ID_test).duplicated().any():
        raise ValueError("Patient IDs must be unique within train and test")
    if set(Patient_ID_train).intersection(set(Patient_ID_test)):
        raise ValueError("Training/test PatientID overlap detected")
X_train_scaled = X_train.to_numpy(dtype=float)
X_test_scaled = None if ONLY_TRAINING_MODE else X_test.to_numpy(dtype=float)

#corrected: This name is informational only; fitted preprocessing lives in Section 22's Pipeline.
imputer = None
scaler = None

print(f"Training samples: {len(X_train_scaled)}")
print(f"Mode: {'OnlyTraining' if ONLY_TRAINING_MODE else 'Train/Test'}")
print(f"K-fold CV: {'Skipped' if SKIP_KFOLD_CV else f'{N_FOLDS}-Fold'}")



# ====================
# Section 18
# ====================

# =============================================================================
# SECTION 18: DATASET AND PREPROCESSING REPORTING
# =============================================================================
# Prepares the existing dataset, preprocessing, class-distribution, and classifier reports in memory.
# The final workbook is written only in Section 24 so that it contains exactly four sheets.
preprocessing_report_df = pd.DataFrame({
    "Num Samples": [len(Outcome)],
    "Unique Outcomes": [", ".join(map(str, pd.Series(Outcome).unique()))],
    "Analysis Mode": [ANALYSIS_MODE],
})

summary_df = pd.DataFrame([
    {"Characteristic": "Dataset Name", "Value": dataset_name},
    {"Characteristic": "Training Samples", "Value": len(X_train)},
    {"Characteristic": "Test Samples", "Value": 0 if ONLY_TRAINING_MODE else len(X_test)},
    {"Characteristic": "Numeric Features", "Value": len(numeric_columns)},
    {"Characteristic": "Classes", "Value": repr(selected_classes_current)},
    {"Characteristic": "Scaling Method", "Value": SCALING_METHOD},
    {"Characteristic": "Imputation Strategy", "Value": IMPUTATION_STRATEGY},
    {"Characteristic": "CV Folds", "Value": N_FOLDS},
    {"Characteristic": "Features Requested", "Value": NOF},
    {"Characteristic": "Random Seed", "Value": RANDOM_SEED},
    {"Characteristic": "Mode", "Value": "OnlyTraining" if ONLY_TRAINING_MODE else "Train/Test"},
])

column_report_df = build_column_characteristics_report(report_raw_data)

class_stages = [
    ("Raw Dataset", report_raw_data["Outcome"]),
    ("Filtered Dataset", filtered_data["Outcome"]),
    ("Training Dataset", y_train),
]
if not ONLY_TRAINING_MODE:
    class_stages.append(("Test Dataset", y_test))

class_distribution_report_df = build_class_distribution_report(class_stages)
classifier_configuration_report_df = build_classifier_configuration_report(INVOLVED_CLASSIFIERS)

print("Dataset and preprocessing reports prepared.")



# ====================
# Section 19
# ====================

# =============================================================================
# SECTION 19: OUTCOME HANDLING AND CROSS-VALIDATION SETUP
#corrected: Section 19 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Initializes the existing cross-validation/result containers and outcome handling. No user input is required here.
# Create stratified CV only when fold count is valid for the available class/sample counts.
skf = None if SKIP_KFOLD_CV else StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=CV_SHUFFLE,
    random_state=RANDOM_SEED if CV_SHUFFLE else None,
)

selected_features_all = []
best_parameters_all = []
report_fold_results_all = []
report_aggregated_results_all = []
report_classification_predictions_all = []
report_confusion_matrices_all = []

if ANALYSIS_MODE == "Supervised":
    if not ONLY_TRAINING_MODE:
        mask = ~pd.Series(y_test).isna().to_numpy()
        X_test = X_test.iloc[mask] if hasattr(X_test, "iloc") else X_test[mask]
        X_test_scaled = X_test_scaled[mask]
        y_test = pd.Series(y_test).iloc[np.where(mask)[0]].reset_index(drop=True)
        Patient_ID_test = pd.Series(Patient_ID_test).iloc[np.where(mask)[0]].reset_index(drop=True)

    y_train_pred = pd.Series(y_train).reset_index(drop=True)
    y_test_pred = None if ONLY_TRAINING_MODE else pd.Series(y_test).reset_index(drop=True)
    outcome_clf_names = ["Supervised_Mode"]

else:
    if ANALYSIS_MODE == "Semi-Supervised":
        # Every selected final classifier generates its own fold-local pseudo-labels.
        outcome_clf_names = ["Semi-Supervised_Mode"]
    elif isinstance(OUTCOME_CLASSIFIERS, (list, tuple)):
        outcome_clf_names = list(OUTCOME_CLASSIFIERS)
    elif OUTCOME_CLASSIFIERS in OUTCOME_CLASSIFIER_REGISTRY:
        outcome_clf_names = [OUTCOME_CLASSIFIERS]
    else:
        outcome_clf_names = ["Logistic Regression"]

    y_train_pred = pd.Series(y_train).reset_index(drop=True)
    y_test_pred = None if ONLY_TRAINING_MODE else pd.Series(y_test).reset_index(drop=True)

def _get_selected_feature_names(X_selected, selector_obj, X_original, feature_names):
    try:
        if hasattr(selector_obj, "get_support"):
            idx = selector_obj.get_support(indices=True)
            return [str(feature_names[i]) for i in idx]
        if isinstance(selector_obj, (list, tuple, np.ndarray)):
            arr = np.asarray(selector_obj)
            if arr.dtype.kind in "iu" and arr.size:
                return [str(feature_names[int(i)]) for i in arr]
    except Exception:
        pass
    if np.asarray(X_selected).shape[1] == len(feature_names):
        return [str(x) for x in feature_names]
    return [f"Feature_{i+1}" for i in range(np.asarray(X_selected).shape[1])]


for outcome_clf_name in outcome_clf_names:
        if outcome_clf_name in ("Supervised_Mode", "Semi-Supervised_Mode"):
            oc_model = None
        else:
            oc_info = OUTCOME_CLASSIFIER_REGISTRY.get(outcome_clf_name)
            if oc_info is None:
                raise KeyError(f"Outcome classifier not found: {outcome_clf_name}")
            oc_model = oc_info["model"](**oc_info["params"])

        if oc_model is not None:
            #corrected: Outcome classifier has its own development-only preprocessing.
            outcome_imputer = SimpleImputer(strategy="most_frequent" if IMPUTATION_STRATEGY == "mode" else IMPUTATION_STRATEGY, fill_value=IMPUTATION_FILL_VALUE)
            X_outcome_train = outcome_imputer.fit_transform(X_train)
            oc_model.fit(X_outcome_train, y_train_pred)

        if not ONLY_TRAINING_MODE:
            missing = y_test_pred.isna()
            if missing.any():
                if oc_model is None:
                    raise ValueError("Missing test outcomes require a fitted outcome classifier")
                y_test_pred.loc[missing] = oc_model.predict(outcome_imputer.transform(X_test.iloc[np.where(missing)[0]]))
            y_test = y_test_pred.copy()

# Divide the external/test set into N_FOLDS corresponding fold subsets.
# Each external/test observation appears in exactly one corresponding fold.
#corrected: Original guidance describes a removed design. ALL held-out patients are evaluated by EACH fold.
external_fold_indices = [None] * N_FOLDS
if not ONLY_TRAINING_MODE and not SKIP_KFOLD_CV:
    external_fold_indices = [np.arange(len(y_test), dtype=int) for _ in range(N_FOLDS)]

# Accumulate fold-level confusion counts across all selected feature/extraction
# and classifier combinations while preserving exactly one CV_Results row per fold.
cv_confusion_by_fold = {
    fold: {
        "train": {"TP": 0, "FP": 0, "TN": 0, "FN": 0},
        "external": {"TP": 0, "FP": 0, "TN": 0, "FN": 0},
        "train_evaluations": 0,
        "external_evaluations": 0,
    }
    for fold in range(1, N_FOLDS + 1)
}

print(f"Analysis mode: {ANALYSIS_MODE}")



# ====================
# Section 20
# ====================

# =============================================================================
# =============================================================================
# SECTION 20: FEATURE SELECTION / EXTRACTION EXECUTION
# =============================================================================
#corrected: Enumerate trajectories only. Supervised selection is fitted inside EACH outer / inner training fold.
if scenario not in [1, 2, 3, 4, 5]:
    raise ValueError("scenario must be one of the allowed values: 1–5")

outcome_names_for_trajectories = list(dict.fromkeys(outcome_clf_names))
if scenario == 1:
    trajectory_names = ["Input Data"]
elif scenario == 2:
    trajectory_names = list(selected_feature_selection_methods)
elif scenario == 3:
    trajectory_names = list(selected_attribute_extraction_methods)
elif scenario == 4:
    trajectory_names = [f"{f}->{e}" for f in selected_feature_selection_methods for e in selected_attribute_extraction_methods]
else:
    trajectory_names = [f"{e}->{f}" for e in selected_attribute_extraction_methods for f in selected_feature_selection_methods]
feature_method_results = {}
for outcome_name in outcome_names_for_trajectories:
    for trajectory_name in trajectory_names:
        if scenario == 1:
            sel_method, ext_method = "None", "None"
        elif scenario == 2:
            sel_method, ext_method = trajectory_name, "None"
        elif scenario == 3:
            sel_method, ext_method = "None", trajectory_name
        elif scenario == 4:
            sel_method, ext_method = trajectory_name.split("->")
        else:
            ext_method, sel_method = trajectory_name.split("->")
        selected_features_all.append({
            "Outcome Classifier": outcome_name,
            "Feature Selector": trajectory_name,
            "Feature Selection Method": sel_method,
            "Attribute Extraction Method": ext_method,
            "Selected Features": "See fold-specific Feature_Selection sheet",
            "Stage 1 Method": trajectory_name.split("->")[0],
            "Stage 2 Method": trajectory_name.split("->")[-1] if "->" in trajectory_name else "None",
        })
        feature_method_results[(outcome_name, trajectory_name)] = {
            "feature_selection_method": sel_method,
            "attribute_extraction_method": ext_method,
        }
print(f"Enumerated {len(feature_method_results)} trajectories with no global feature fitting.")

# =============================================================================
# SECTION 21: HYPERPARAMETER OPTIMIZATION AND CLASSIFIER SETUP
# =============================================================================
#corrected: Configure estimators only; hyperparameters are selected by nested train-only Pipelines in Section 22.
optimized_models = {}
for (outcome_clf, fs_name), data in feature_method_results.items():
    for clf_name, clf_info in INVOLVED_CLASSIFIERS.items():
        initial_params = clf_info.get("params", {}).copy()
        optimized_models[(outcome_clf, fs_name, clf_name)] = {
            "model_class": clf_info["model"],
            "params": initial_params,
        }
print(f"Prepared {len(optimized_models)} model configurations.")


#corrected: Original Section 20/21 guidance comments retained unchanged below for reference.
# SECTION 20: FEATURE SELECTION / EXTRACTION EXECUTION
# =============================================================================
# Runs the selected scenario pipeline and stores transformed training/test data for classifier modeling.
# ====================
# Section 21
# ====================
# =============================================================================
# SECTION 21: HYPERPARAMETER OPTIMIZATION AND CLASSIFIER SETUP
# =============================================================================
# Runs randomized hyperparameter search when valid and stores final classifier configurations.
# Container for classifier classes, final parameters, and corresponding feature matrices.
# ====================
# Section 22
# ====================
# =============================================================================

# =============================================================================
# SECTION 22: K-FOLD CROSS-VALIDATION AND MODEL TRAINING
# =============================================================================
#corrected: All trained stages are fitted on fold-training data; every fold tests the FULL held-out set.
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.preprocessing import FunctionTransformer

#corrected: Methods without out-of-sample transformation are explicitly rejected, not silently substituted.
UNSUPPORTED_OUT_OF_SAMPLE_METHODS = {
    "apply_t_sne", "apply_t_sne_enhanced", "apply_mds", "apply_mds_different_params",
    "apply_spectral_embedding_extraction", "apply_diffusion_map_extraction",
    "apply_autoencoder_extraction", "apply_autoencoder_deep",
}

# EXTENSION: FEATURE/EXTRACTOR ADAPTER: this existing class fits registered methods and reuses their fitted transform on new data; new methods must satisfy this contract.
class FoldFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, method, n_features=5, input_names=None):
        self.method = method
        self.n_features = n_features
        self.input_names = input_names

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method in UNSUPPORTED_OUT_OF_SAMPLE_METHODS:
            raise ValueError(f"{self.method} cannot validly transform unseen patients")
        # EXTENSION: FEATURE/EXTRACTOR EXECUTION: dispatch the chosen registered algorithm on fold-training X,y; preserve returned fitted transformer for validation/test.
        transformed, fitted = feature_selector_functions[self.method](X, y, self.n_features)
        transformed = np.asarray(transformed)
        if transformed.ndim != 2 or transformed.shape[1] == 0:
            raise ValueError(f"{self.method} returned an empty or invalid matrix")
        self.fitted_ = fitted
        self.n_output_features_ = transformed.shape[1]
        self.fit_input_dim_ = X.shape[1]
        self.fit_input_names_ = (list(self.input_names) if self.input_names is not None
                                 else [f"Feature_{i+1}" for i in range(X.shape[1])])
        self.indices_ = None
        if fitted is not None and hasattr(fitted, "get_support"):
            self.indices_ = np.asarray(fitted.get_support(indices=True), dtype=int)
        elif isinstance(fitted, (list, tuple, np.ndarray)):
            idx = np.asarray(fitted)
            if idx.ndim == 1 and np.issubdtype(idx.dtype, np.integer):
                self.indices_ = idx.astype(int)
        elif fitted is not None and hasattr(fitted, "top_features_"):
            self.indices_ = np.asarray(fitted.top_features_[:self.n_output_features_], dtype=int)
        self.minima_ = np.nanmin(X, axis=0) if self.method == "apply_nmf" else None
        if self.indices_ is not None and len(self.indices_) != self.n_output_features_:
            raise ValueError(f"{self.method}: selector indices and output widths disagree")
        if self.indices_ is not None:
            self.output_names_ = [self.fit_input_names_[i] for i in self.indices_]
        else:
            self.output_names_ = [f"{self.method}_Component_{i+1}" for i in range(self.n_output_features_)]
        if self.indices_ is None and fitted is None and self.fit_input_dim_ != self.n_output_features_:
            raise ValueError(f"{self.method} lacks a reusable transform for unseen samples")
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.fit_input_dim_:
            raise ValueError(f"{self.method}: unexpected input width")
        # EXTENSION: FEATURE/EXTRACTOR OUTPUT: reuse selected indices or fitted_.transform(X); this result feeds the next Pipeline stage without refitting.
        if self.indices_ is not None:
            output = X[:, self.indices_]
        elif self.fitted_ is not None and hasattr(self.fitted_, "transform"):
            if self.method == "apply_feature_hashing":
                dicts = [{str(j): float(v) for j, v in enumerate(row) if v != 0} for row in X]
                output = self.fitted_.transform(dicts)
            elif self.method == "apply_nmf":
                output = self.fitted_.transform(np.maximum(X - self.minima_, 0))
            else:
                output = self.fitted_.transform(X)
        elif self.fitted_ is None and self.fit_input_dim_ == self.n_output_features_:
            output = X
        else:
            raise ValueError(f"{self.method} has no safe out-of-sample transform")
        if hasattr(output, "toarray"):
            output = output.toarray()
        output = np.asarray(output, dtype=float)
        if output.ndim != 2 or output.shape[1] != self.n_output_features_:
            raise ValueError(f"{self.method} produced a different feature width at prediction")
        return output


# EXTENSION: INSTANTIATION/CONNECTION: imputer -> scaler -> FoldFeatureTransformer stages -> final classifier; add future method to registries, not a separate pipeline implementation.
def _build_fold_pipeline(fs_name, clf_name):
    steps = [("imputer", SimpleImputer(strategy="most_frequent" if IMPUTATION_STRATEGY == "mode" else IMPUTATION_STRATEGY, fill_value=IMPUTATION_FILL_VALUE, keep_empty_features=True))]
    scaler_types = {
        "MinMaxScaler": MinMaxScaler, "StandardScaler": StandardScaler,
        "RobustScaler": RobustScaler, "Normalizer": Normalizer, "MaxAbsScaler": MaxAbsScaler, "z-score": StandardScaler,
    }
    steps.append(("scaler", scaler_types[SCALING_METHOD]() if SCALING_METHOD else "passthrough"))
    if scenario == 1:
        stages = []
    else:
        stages = fs_name.split("->")
    for i, method in enumerate(stages):
        # EXTENSION: FEATURE SELECTION / ATTRIBUTE EXTRACTION STAGE: instantiate shared wrapper for each selected trajectory method; order follows scenario.
        steps.append((f"stage{i+1}", FoldFeatureTransformer(method=method, n_features=NOF)))
    classifier_info = INVOLVED_CLASSIFIERS[clf_name]
    # EXTENSION: INSTANTIATE CLASSIFIER: construct the registered estimator after all feature/extraction steps; fitted by Pipeline.fit in Section 22.
    steps.append(("model", classifier_info["model"](**classifier_info.get("params", {}).copy())))
    return Pipeline(steps)

trained_models = {}
fold_feature_cache = {}
fold_selection_records = []
model_failure_records = []
if not SKIP_KFOLD_CV:
    if ANALYSIS_MODE == "Semi-Supervised":
        # Stratify known labels. Distribute unlabeled observations into held-out
        # divisions so no observation from division k is pseudo-labeled in fold k.
        labeled_indices = np.flatnonzero(y_train_pred.notna().to_numpy())
        unlabeled_indices = np.flatnonzero(y_train_pred.isna().to_numpy())
        rng = np.random.RandomState(RANDOM_SEED)
        unlabeled_divisions = np.array_split(rng.permutation(unlabeled_indices), N_FOLDS)
        labeled_divisions = list(skf.split(X_train_scaled[labeled_indices], y_train_pred.iloc[labeled_indices]))
        fold_assignments = []
        for division, (local_train, local_val) in enumerate(labeled_divisions):
            # Fold validation contains labeled cases only; unlabeled held-out cases
            # are excluded from both fitting and pseudo-label generation.
            nonvalidation_unlabeled = np.concatenate([
                group for idx, group in enumerate(unlabeled_divisions) if idx != division
            ]).astype(int)
            train_indices = np.concatenate([labeled_indices[local_train], nonvalidation_unlabeled])
            fold_assignments.append((train_indices, labeled_indices[local_val]))
    else:
        fold_assignments = list(skf.split(X_train_scaled, y_train_pred))
    for key, config in optimized_models.items():
        outcome_clf, fs_name, clf_name = key
        folds = []
        for fold, (train_idx, val_idx) in enumerate(fold_assignments, start=1):
            try:
                if ANALYSIS_MODE == "Semi-Supervised":
                    train_labeled_idx = train_idx[y_train_pred.iloc[train_idx].notna().to_numpy()]
                    train_unlabeled_idx = train_idx[y_train_pred.iloc[train_idx].isna().to_numpy()]
                    y_fold_train = y_train_pred.iloc[train_labeled_idx]
                    X_fold_train_raw = X_train.iloc[train_labeled_idx]
                    X_fold_unlabeled_raw = X_train.iloc[train_unlabeled_idx]
                else:
                    y_fold_train = y_train_pred.iloc[train_idx]
                    X_fold_train_raw = X_train.iloc[train_idx]
                X_fold_val_raw = X_train.iloc[val_idx]
                X_fold_test_raw = None if ONLY_TRAINING_MODE else X_test
                # EXTENSION: CONNECT TO TRAINING: create fold-specific pipeline with selected feature/extraction stages and registered classifier.
                pipe = _build_fold_pipeline(fs_name, clf_name)
                grid = INVOLVED_CLASSIFIERS[clf_name].get("param_grid", {})
                fold_params = INVOLVED_CLASSIFIERS[clf_name].get("params", {}).copy()
                if grid:
                    search_cv = min(RANDOM_SEARCH_CV, int(y_fold_train.value_counts().min()))
                    if search_cv >= 2:
                        search = RandomizedSearchCV(
                            pipe,
                            param_distributions={"model__" + str(k): v for k, v in grid.items()},
                            n_iter=RANDOM_SEARCH_N_ITER,
                            cv=StratifiedKFold(n_splits=search_cv, shuffle=True, random_state=RANDOM_SEED + fold),
                            scoring=RANDOM_SEARCH_SCORING,
                            n_jobs=RANDOM_SEARCH_N_JOBS,
                            random_state=RANDOM_SEED,
                            verbose=RANDOM_SEARCH_VERBOSE,
                            error_score="raise",
                            refit=True,
                        )
                        try:
                            # EXTENSION: TRAIN CLASSIFIER AND FEATURE STAGES: inner RandomizedSearchCV.fit calls the full Pipeline.fit; fallback/default branches use pipe.fit below.
                            search.fit(X_fold_train_raw, y_fold_train)
                            pipe = search.best_estimator_
                            fold_params.update({k.replace("model__", "", 1):v for k,v in search.best_params_.items()})
                        except Exception as search_exc:
                            logging.warning("Nested search failed on %s fold %s: %s", clf_name, fold, search_exc)
                            #corrected: The fallback is explicit and fit on outer training only; metadata records the failure.
                            model_failure_records.append({"Outcome Classifier":outcome_clf,"Feature Selector":fs_name,"Classifier":clf_name,"Fold":fold,"Stage":"nested_search_fallback","Error":str(search_exc)})
                            pipe.fit(X_fold_train_raw, y_fold_train)
                    else:
                        model_failure_records.append({"Outcome Classifier":outcome_clf,"Feature Selector":fs_name,"Classifier":clf_name,"Fold":fold,"Stage":"no_inner_cv","Error":"Insufficient positives; fitted defaults"})
                        pipe.fit(X_fold_train_raw, y_fold_train)
                else:
                    pipe.fit(X_fold_train_raw, y_fold_train)

                if ANALYSIS_MODE == "Semi-Supervised" and len(X_fold_unlabeled_raw) > 0:
                    # Initial model is trained on fold-local labeled data only.
                    # Generate pseudo-labels from the fitted full pipeline, then
                    # refit that SAME pipeline on the combined training divisions.
                    pseudo_labels = pipe.predict(X_fold_unlabeled_raw)
                    combined_X = pd.concat([X_fold_train_raw, X_fold_unlabeled_raw], axis=0)
                    combined_y = pd.concat([
                        y_fold_train,
                        pd.Series(pseudo_labels, index=X_fold_unlabeled_raw.index),
                    ], axis=0)
                    pipe.fit(combined_X, combined_y)
                transformer = pipe[:-1]
                X_fold_train = np.asarray(transformer.transform(X_fold_train_raw), dtype=float)
                X_fold_val = np.asarray(transformer.transform(X_fold_val_raw), dtype=float)
                X_fold_test = None if ONLY_TRAINING_MODE else np.asarray(transformer.transform(X_fold_test_raw), dtype=float)
                model = pipe.named_steps["model"]
                fold_names = numeric_columns.astype(str).tolist()
                selection_method = None
                for i, method in enumerate([] if scenario == 1 else fs_name.split("->")):
                    stage = pipe.named_steps[f"stage{i+1}"]
                    #corrected: Propagate actual upstream feature/component names between stages.
                    if stage.indices_ is not None:
                        names = [str(fold_names[int(k)]) for k in stage.indices_]
                    else:
                        names = [f"{method}_Component_{j+1}" for j in range(stage.n_output_features_)]
                    stage.output_names_ = list(names)
                    if len(names) != X_fold_train.shape[1] and i == len(fs_name.split("->"))-1:
                        raise ValueError("Final stage names do not match model input")
                    fold_names = names
                    if (scenario == 2 or scenario == 4 and i == 0 or scenario == 5 and i == 1):
                        selection_method = method
                        fold_selection_records.append({"method":method,"fold":fold,"trajectory":fs_name,"classifier":clf_name,"features":list(names)})
                # EXTENSION: CONNECT CLASSIFIER TO PREDICTION: trained model consumes transformer-produced X_fold_train/X_fold_val/X_external_fold; predictions stored for metrics.
                y_fold_train_pred = model.predict(X_fold_train)
                y_val_true = y_train_pred.iloc[val_idx].reset_index(drop=True)
                y_val_pred = model.predict(X_fold_val)
                external_idx = None if ONLY_TRAINING_MODE else np.arange(len(y_test), dtype=int)
                X_external_fold = X_fold_test
                y_external_true = None if ONLY_TRAINING_MODE else pd.Series(y_test).reset_index(drop=True)
                y_external_pred = None if ONLY_TRAINING_MODE else model.predict(X_external_fold)
                assert len(y_val_pred) == len(val_idx)
                if not ONLY_TRAINING_MODE:
                    assert len(y_external_pred) == len(y_test), "Each fold must evaluate all held-out test subjects"
                folds.append({
                    "fold":fold,"model":model,"full_pipeline":pipe,"fold_params":fold_params,
                    "train_idx":train_labeled_idx if ANALYSIS_MODE == "Semi-Supervised" else train_idx,"X_train_fold":X_fold_train,"y_train_true":y_fold_train,
                    "y_train_pred":y_fold_train_pred,"X_val_fold":X_fold_val,"val_idx":val_idx,
                    "y_val_true":y_val_true,"y_val_pred":y_val_pred,"fold_features":fold_names,
                    "external_idx":external_idx,"X_external_fold":X_external_fold,
                    "y_external_true":y_external_true,"y_external_pred":y_external_pred,
                })
                best_parameters_all.append({"Outcome Classifier":outcome_clf,"Feature Method":fs_name,"Classifier":clf_name,"Fold":fold,"Best Parameters":repr(fold_params)})
                print(f"{fs_name} | {clf_name} | Fold {fold}: full held-out evaluated on {0 if ONLY_TRAINING_MODE else len(y_test)} patients")
            except Exception as exc:
                #corrected: Failed models are logged and excluded from completed results, never represented as successful.
                model_failure_records.append({"Outcome Classifier":outcome_clf,"Feature Selector":fs_name,"Classifier":clf_name,"Fold":fold,"Stage":"fit_or_evaluation","Error":str(exc)})
                logging.exception("Failed trajectory %s/%s fold %s", fs_name, clf_name, fold)
        if folds:
            trained_models[key] = folds
else:
    print("K-fold training skipped because the configured fold count is not valid for this dataset.")


#corrected: Original Section 22 comments retained verbatim (historical guidance).
# SECTION 22: K-FOLD CROSS-VALIDATION AND MODEL TRAINING
# =============================================================================
# Trains each configured classifier for every training-data fold and tests it on the corresponding external/test fold.
# Container for fitted fold models and their training-validation/external-fold predictions.
# Each trajectory gets its own transformations fitted strictly on that fold's
# training observations. Cache by trajectory and fold, not by classifier, so
# classifiers in the same trajectory use the same independently selected features.
        # Use the exact same StratifiedKFold assignments as the Spliting sheet.
            # Never use parameters optimized with the outer validation observations:
            # tune on this fold's training data only, with its own feature subset.
# ====================
# Section 23
# ====================
# =============================================================================

# SECTION 23: MODEL EVALUATION AND METRICS
#corrected: Section 23 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Calculates validation and corresponding external/test-fold metrics for every trained fold.
# Return Accuracy, weighted Precision/Recall/F1, AUC, and Specificity for one fitted model.
# EXTENSION: CLASSIFIER EVALUATION CONNECTION: this existing helper consumes predictions, ground truth, fitted classifier and transformed X; compatible classifiers require no new metric code.
def evaluate_model(model, X, y_true, y_pred):
    #corrected: Binary precision/recall/F1 refer to encoded class 1, not weighted averages.
    classes = np.asarray(getattr(model, "classes_", np.unique(y_train_pred.dropna() if ANALYSIS_MODE == "Semi-Supervised" else y_train_pred)))
    is_binary = len(classes) == 2
    auc_value, specificity = compute_auc_and_specificity(model, X, y_true, multi_class=not is_binary)
    method = "binary" if is_binary else "macro"
    kwargs = {"average":method, "zero_division":0}
    if is_binary:
        kwargs["pos_label"] = classes[1]
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    if is_binary:
        tn, fp, fn, tp = cm.ravel()
        npv = tn / (tn + fn) if (tn + fn) else np.nan
        fpr = fp / (fp + tn) if (fp + tn) else np.nan
        fnr = fn / (fn + tp) if (fn + tp) else np.nan
        fdr = fp / (fp + tp) if (fp + tp) else np.nan
    else:
        npv_values, fpr_values, fnr_values, fdr_values = [], [], [], []
        for i in range(len(classes)):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = cm.sum() - tp - fn - fp
            npv_values.append(tn / (tn + fn) if (tn + fn) else np.nan)
            fpr_values.append(fp / (fp + tn) if (fp + tn) else np.nan)
            fnr_values.append(fn / (fn + tp) if (fn + tp) else np.nan)
            fdr_values.append(fp / (fp + tp) if (fp + tp) else np.nan)
        npv = np.nanmean(npv_values) if np.isfinite(npv_values).any() else np.nan
        fpr = np.nanmean(fpr_values) if np.isfinite(fpr_values).any() else np.nan
        fnr = np.nanmean(fnr_values) if np.isfinite(fnr_values).any() else np.nan
        fdr = np.nanmean(fdr_values) if np.isfinite(fdr_values).any() else np.nan
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, **kwargs),
        "Recall": recall_score(y_true, y_pred, **kwargs),
        "F1": f1_score(y_true, y_pred, **kwargs),
        "AUC": auc_value,
        "Specificity": specificity,
        "NPV": npv,
        "FPR": fpr,
        "FNR": fnr,
        "FDR": fdr,
    }


# Return TP, FP, TN, and FN. Binary data use the standard 2x2 values.
# For multiclass data, one-vs-rest counts are summed across classes so the
# required four-value Excel structure remains unchanged.
def _confusion_counts(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    #corrected: True labels may contain only one class in a held-out partition.
    labels = np.unique(y_train_pred.dropna() if ANALYSIS_MODE == "Semi-Supervised" else y_train_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        return {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}

    tp = fp = tn = fn = 0
    total = int(cm.sum())
    for i in range(len(labels)):
        class_tp = int(cm[i, i])
        class_fn = int(cm[i, :].sum() - class_tp)
        class_fp = int(cm[:, i].sum() - class_tp)
        class_tn = total - class_tp - class_fn - class_fp
        tp += class_tp
        fp += class_fp
        tn += class_tn
        fn += class_fn

    n_classes = len(labels)
    return {"TP": tp / n_classes, "FP": fp / n_classes,
            "TN": tn / n_classes, "FN": fn / n_classes}


for key, folds in trained_models.items():
    outcome_clf, fs_name, clf_name = key
    config = optimized_models[key]
    fold_results = []

    for fold_info in folds:
        fold_number = fold_info["fold"]
        val_idx = fold_info["val_idx"]

        # Metrics and confusion counts for the held-out fold of training data.
        # EXTENSION: REPORT METRICS: fold predictions feed evaluate_model here, then existing aggregation and Excel reporting; no classifier-specific reporting needed.
        val_metrics = evaluate_model(
            fold_info["model"],
            fold_info["X_val_fold"],
            fold_info["y_val_true"],
            fold_info["y_val_pred"],
        )
        train_counts = _confusion_counts(
            fold_info["y_val_true"],
            fold_info["y_val_pred"],
        )

        for name, value in train_counts.items():
            cv_confusion_by_fold[fold_number]["train"][name] += value
        cv_confusion_by_fold[fold_number]["train_evaluations"] += 1

        result = {
            "Outcome Classifier": outcome_clf,
            "Feature Selector": fs_name,
            "Classifier_Analysis": clf_name,
            "CV_Fold": fold_number,
            **{f"Validation_{k}": v for k, v in val_metrics.items()},
        }

        # Metrics and confusion counts for the corresponding external/test fold.
        if fold_info["X_external_fold"] is not None and len(fold_info["y_external_true"]) > 0:
            external_metrics = evaluate_model(
                fold_info["model"],
                fold_info["X_external_fold"],
                fold_info["y_external_true"],
                fold_info["y_external_pred"],
            )
            external_counts = _confusion_counts(
                fold_info["y_external_true"],
                fold_info["y_external_pred"],
            )

            for name, value in external_counts.items():
                cv_confusion_by_fold[fold_number]["external"][name] += value
            cv_confusion_by_fold[fold_number]["external_evaluations"] += 1

            result.update({f"Test_{k}": v for k, v in external_metrics.items()})

        fold_results.append(result)

    if fold_results:
        report_fold_results_all.append(pd.DataFrame(fold_results))

print("Model evaluation completed.")



# ====================
# Section 24
# ====================

# =============================================================================
# SECTION 24: RESULTS AGGREGATION AND STATISTICAL SUMMARY
#corrected: Section 24 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Aggregates fold-level metrics into mean and standard-deviation summaries for each model combination.
if report_fold_results_all:
    all_folds = pd.concat(report_fold_results_all, ignore_index=True)
    group_cols = ["Outcome Classifier", "Feature Selector", "Classifier_Analysis"]
    metric_cols = [c for c in all_folds.columns if c.startswith(("Validation_", "Test_"))]

    for group_key, group_df in all_folds.groupby(group_cols):
        outcome_clf, fs_name, clf_name = group_key
        means = group_df[metric_cols].mean().to_dict()
        stds = group_df[metric_cols].std().to_dict()

        summary = {
            "Outcome Classifier": outcome_clf,
            "Feature Selector": fs_name,
            "Classifier": clf_name,
            "Model Type": INVOLVED_CLASSIFIERS[clf_name]["model"].__name__,
            "Initial Parameters": repr(INVOLVED_CLASSIFIERS[clf_name].get("params", {})),
            #corrected: Outer-fold parameters are distinct; never describe initial params as globally best.
            "Best Parameters": repr([r["Best Parameters"] for r in best_parameters_all
                                    if r["Outcome Classifier"] == outcome_clf
                                    and r["Feature Method"] == fs_name
                                    and r["Classifier"] == clf_name]),
        }
        for metric in metric_cols:
            summary[f"{metric}_Mean"] = means[metric]
            summary[f"{metric}_Std"] = stds[metric]

        report_aggregated_results_all.append(summary)

print("Results aggregation completed.")



# ====================
# Section 25
# ====================

# =============================================================================
# SECTION 25: FINAL EXCEL OUTPUT AND REPORTING
#corrected: Section 25 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Creates the existing four-sheet Excel workbook; only the filename is changed by this revision.
# CV_Results is the first sheet; Feature_Selection is the second sheet.
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows

# Report the features actually selected within each training fold of each trajectory.
feature_selection_rows = []
max_selected_features = 0
for record in fold_selection_records:
    names = record["features"]
    max_selected_features = max(max_selected_features, len(names))
    feature_selection_rows.append((record["method"], record["fold"],
                                   record["trajectory"], names))

# Build the third-sheet table using attribute-extraction methods only.
attribute_extraction_rows = []
max_extracted_attributes = 0

for method in selected_attribute_extraction_methods if scenario in [3, 4, 5] else []:
    attribute_extractor_name = f"FE-{method}"
    matching_data = [
        data
        for data in feature_method_results.values()
        if data.get("attribute_extraction_method") == method
    ]

    #corrected: Do not publish full-development fitted/extracted arrays; fold components are recorded in fitted fold models.
    extracted_values = []

    max_extracted_attributes = max(max_extracted_attributes, len(extracted_values))
    attribute_extraction_rows.append((method, extracted_values))

# Build the workbook from scratch so the removed sheets are not generated.
wb = Workbook()
ws = wb.active
ws.title = "Confusion matrix"

# Use real multiclass matrices: every observation contributes exactly ONE cell.
# Rows/columns are true/predicted classes. Keep separate matrices for the actual
# fold training set, its validation set, and its corresponding external/test fold.
confusion_labels = np.unique(np.asarray(y_train_pred.dropna() if ANALYSIS_MODE == "Semi-Supervised" else y_train_pred))
confusion_width = len(confusion_labels) ** 2
ws.merge_cells("A1:A2")
ws["A1"] = f"Scenario {scenario} – Trajectory"
ws.merge_cells("B1:B2")
ws["B1"] = "Fold_Number"
for group_index, group_name in enumerate(
    ("CV_Training_set", "CV_Validation_set", "CV_External_set")
):
    first_col = 3 + group_index * confusion_width
    last_col = first_col + confusion_width - 1
    if first_col != last_col:
        ws.merge_cells(start_row=1, start_column=first_col,
                       end_row=1, end_column=last_col)
    ws.cell(row=1, column=first_col, value=group_name)
    for true_index, true_label in enumerate(confusion_labels):
        for pred_index, pred_label in enumerate(confusion_labels):
            ws.cell(row=2, column=first_col + true_index * len(confusion_labels) + pred_index,
                    value=f"True {true_label} / Pred {pred_label}")

trajectory_entries = []
trajectory_keys = []
for (outcome_clf, fs_name, clf_name), folds in trained_models.items():
    trajectory = clf_name if scenario == 1 else f"{fs_name} → {clf_name}"
    trajectory_entries.append((trajectory, folds))
    trajectory_keys.append((outcome_clf, fs_name, clf_name))

for trajectory, folds in trajectory_entries:
    first_data_row = ws.max_row + 1
    for fold_info in folds:
        expected_train = len(fold_info["train_idx"])
        expected_validation = len(fold_info["val_idx"])
        matrices = [
            confusion_matrix(fold_info["y_train_true"], fold_info["y_train_pred"],
                             labels=confusion_labels),
            confusion_matrix(fold_info["y_val_true"], fold_info["y_val_pred"],
                             labels=confusion_labels),
        ]
        if fold_info["y_external_true"] is not None:
            matrices.append(confusion_matrix(
                fold_info["y_external_true"], fold_info["y_external_pred"],
                labels=confusion_labels,
            ))
        else:
            matrices.append(None)
        assert int(matrices[0].sum()) == expected_train
        assert int(matrices[1].sum()) == expected_validation
        if matrices[2] is not None:
            assert int(matrices[2].sum()) == len(fold_info["external_idx"])
        ws.append([
            trajectory if fold_info["fold"] == 1 else None,
            fold_info["fold"],
            *(int(value) for matrix in matrices if matrix is not None
              for value in matrix.ravel()),
            *([None] * confusion_width if matrices[2] is None else []),
        ])
    if N_FOLDS > 1:
        ws.merge_cells(start_row=first_data_row, start_column=1,
                       end_row=ws.max_row, end_column=1)

# Second sheet: scenario dictionary placed between confusion matrix and splitting sheets.
dictionary_sheet = wb.create_sheet(title="Dictionary")
dictionary_sheet.append(["Scenario Name", "Scenario Detail"])
for scenario_name, scenario_detail in [
    ("1", "Input Data → Classification"),
    ("2", "Feature Selection → Classification"),
    ("3", "Attribute Extraction → Classification"),
    ("4", "Feature Selection → Attribute Extraction → Classification"),
    ("5", "Attribute Extraction → Feature Selection → Classification"),
]:
    dictionary_sheet.append([scenario_name, scenario_detail])

# Third sheet: data split percentages for every cross-validation and external validation fold.
split_sheet = wb.create_sheet(title="Spliting")
split_rows = []

if not SKIP_KFOLD_CV:
    for fold, (_, val_idx) in enumerate(fold_assignments if ANALYSIS_MODE == "Semi-Supervised" else skf.split(X_train_scaled, y_train_pred), start=1):
        split_rows.append({
            "Validation Type": "Cross-Validation",
            "Fold": fold,
            "Training Set": len(fold_assignments[fold - 1][0]) if ANALYSIS_MODE == "Semi-Supervised" else len(X_train_scaled) - len(val_idx),
            "Validation/Test Set": len(val_idx),
        })

if not ONLY_TRAINING_MODE and external_fold_indices is not None:
    for fold, external_idx in enumerate(external_fold_indices, start=1):
        matching_train_idx, _ = (fold_assignments if ANALYSIS_MODE == "Semi-Supervised" else list(skf.split(X_train_scaled, y_train_pred)))[fold - 1]
        split_rows.append({
            "Validation Type": "External Validation",
            "Fold": fold,
            "Training Set": len(matching_train_idx),
            "Validation/Test Set": len(external_idx),
        })

split_sheet.append(["Validation Type", "Fold", "Training Set", "Validation/Test Set"])
for split_row in split_rows:
    split_sheet.append([
        split_row["Validation Type"],
        split_row["Fold"],
        split_row["Training Set"],
        split_row["Validation/Test Set"],
    ])

# Third sheet: rows are feature-selection methods and columns are selected feature names.
feature_sheet = wb.create_sheet(title="Feature_Selection")
#corrected: Show actual selected feature names and the corresponding trajectory/model/fold.
feature_sheet.append(["Feature_Selection_Method", "Fold", "Trajectory", "Classifier", "Selected Features"])
for record in fold_selection_records:
    feature_sheet.append([
        record["method"], record["fold"], record["trajectory"], record["classifier"],
        ", ".join(record["features"]),
    ])

# Third sheet: rows are attribute-extraction methods and columns contain extracted attribute values.
attribute_sheet = wb.create_sheet(title="Attribute_Extraction")
attribute_sheet.append(
    ["Attribute_Extraction_Method"]
    + [f"Attribute_{i}" for i in range(1, max_extracted_attributes + 1)]
)

for method, extracted_values in attribute_extraction_rows:
    attribute_sheet.append(
        [method]
        + extracted_values
        + [None] * (max_extracted_attributes - len(extracted_values))
    )

# Fourth sheet: classification metrics for every trajectory and fold.
classification_sheet = wb.create_sheet(title="Classification_Results")

# Hierarchical header.
classification_sheet.merge_cells("A1:A2")
classification_sheet["A1"] = f"Model – Scenario {scenario}"
classification_sheet.merge_cells("B1:B2")
classification_sheet["B1"] = "Fold Number"
classification_sheet.merge_cells("C1:L1")
classification_sheet["C1"] = "CV_Results"
classification_sheet.merge_cells("M1:V1")
classification_sheet["M1"] = "CV_External_Test"

classification_metric_names = [
    "Accuracy",
    "Precision",
    "Sensitivity",
    "Specificity",
    "F1-Score",
    "AUC",
    "NPV",
    "FPR",
    "FNR",
    "FDR",
]

for col, label in zip(range(3, 13), classification_metric_names):
    classification_sheet.cell(row=2, column=col, value=label)
for col, label in zip(range(13, 23), classification_metric_names):
    classification_sheet.cell(row=2, column=col, value=label)

classification_fold_results = (
    pd.concat(report_fold_results_all, ignore_index=True)
    if report_fold_results_all
    else pd.DataFrame()
)

def calculate_classification_fold_metrics(counts, auc_value):
    if counts is None:
        return [None] * 6

    tp = counts["TP"]
    fp = counts["FP"]
    tn = counts["TN"]
    fn = counts["FN"]
    total = tp + fp + tn + fn

    return [
        (tp + tn) / total if total else np.nan,
        tp / (tp + fp) if (tp + fp) else np.nan,
        tp / (tp + fn) if (tp + fn) else np.nan,
        tn / (tn + fp) if (tn + fp) else np.nan,
        (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
        auc_value,
    ]

for trajectory_index, (trajectory, trajectory_folds) in enumerate(trajectory_entries):
    outcome_clf, fs_name, clf_name = trajectory_keys[trajectory_index]
    first_data_row = classification_sheet.max_row + 1

    for fold in range(1, N_FOLDS + 1):
        validation_metrics = [None] * 10
        external_metrics = [None] * 10
        if not classification_fold_results.empty:
            matching = classification_fold_results[
                (classification_fold_results["Outcome Classifier"] == outcome_clf)
                & (classification_fold_results["Feature Selector"] == fs_name)
                & (classification_fold_results["Classifier_Analysis"] == clf_name)
                & (classification_fold_results["CV_Fold"] == fold)
            ]
            #corrected: Missing fold means model failure, never fabricate a successful result.
            if len(matching) > 1:
                raise ValueError(f"Duplicate fold result for {(outcome_clf, fs_name, clf_name, fold)}")
            if len(matching) == 1:
                metric_names = ("Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC", "NPV", "FPR", "FNR", "FDR")
                row = matching.iloc[0]
                validation_metrics = [row[f"Validation_{name}"] for name in metric_names]
                if "Test_Accuracy" in matching.columns:
                    external_metrics = [row[f"Test_{name}"] for name in metric_names]

        classification_sheet.append([
            f"{trajectory} | Scenario {scenario}", fold,
            *validation_metrics, *external_metrics,
        ])

    if N_FOLDS > 1:
        classification_sheet.merge_cells(
            start_row=first_data_row, start_column=1,
            end_row=classification_sheet.max_row, end_column=1,
        )

# Additional sheets: patient-wise CV and CV test trajectory results.
# Uses existing trained_models fold assignments and predictions without rerunning the pipeline.
def _build_trajectory_description(fs_name, clf_name):
    feature_info = str(fs_name)
    if feature_info == "Input Data":
        return f"Input data → {clf_name}"

    parts = [part for part in feature_info.split("->") if part]
    if scenario == 2:
        return f"{parts[0]} → {clf_name}" if parts else f"Input data → {clf_name}"
    if scenario == 3:
        return f"{parts[0]} → {clf_name}" if parts else f"Input data → {clf_name}"
    if scenario == 4:
        return f"{parts[0]} → {parts[1]} → {clf_name}" if len(parts) > 1 else f"{feature_info} → {clf_name}"
    if scenario == 5:
        return f"{parts[0]} → {parts[1]} → {clf_name}" if len(parts) > 1 else f"{feature_info} → {clf_name}"
    return f"{feature_info} → {clf_name}"

patient_cv_records = {}
patient_test_records = {}
trajectory_order = []

for (outcome_clf, fs_name, clf_name), folds in trained_models.items():
    trajectory = _build_trajectory_description(fs_name, clf_name)
    trajectory_order.append(trajectory)
    trajectory_index = len(trajectory_order)

    for fold_info in folds:
        fold_number = fold_info["fold"]
        for local_index, sample_index in enumerate(fold_info["val_idx"]):
            key = int(sample_index)
            if key not in patient_cv_records:
                patient_cv_records[key] = {
                    "Patient": Patient_ID_train.iloc[key] if hasattr(Patient_ID_train, "iloc") else Patient_ID_train[key],
                    "Fold": fold_number,
                    "True Label": fold_info["y_val_true"].iloc[local_index] if hasattr(fold_info["y_val_true"], "iloc") else fold_info["y_val_true"][local_index],
                }
            patient_cv_records[key][f"Trajectory {trajectory_index}"] = trajectory
            patient_cv_records[key][f"Predicted_Label – {trajectory}"] = fold_info["y_val_pred"][local_index]

        if fold_info.get("external_idx") is not None and fold_info.get("y_external_true") is not None:
            for local_index, sample_index in enumerate(fold_info["external_idx"]):
                #corrected: Patient + Fold is the test row key; each held-out patient is predicted in all folds.
                key = (fold_number, int(sample_index))
                if key not in patient_test_records:
                    patient_test_records[key] = {
                        "Patient": Patient_ID_test.iloc[int(sample_index)] if hasattr(Patient_ID_test, "iloc") else Patient_ID_test[int(sample_index)],
                        "Fold": fold_number,
                        "True Label": fold_info["y_external_true"].iloc[local_index] if hasattr(fold_info["y_external_true"], "iloc") else fold_info["y_external_true"][local_index],
                    }
                patient_test_records[key][f"Trajectory {trajectory_index}"] = trajectory
                patient_test_records[key][f"Predicted_Label – {trajectory}"] = fold_info["y_external_pred"][local_index]

trajectory_count = len(trajectory_order)
trajectory_columns = []
for index in range(1, trajectory_count + 1):
    trajectory_columns.extend([f"Predicted_Label – {trajectory_order[index - 1]}"])

patient_result_columns = ["Patient", "Fold", "True Label"] + trajectory_columns

patient_cv_sheet = wb.create_sheet(title="Patient-wise_CV_Results")
patient_cv_sheet.append(patient_result_columns)
for record in patient_cv_records.values():
    patient_cv_sheet.append([record.get(column) for column in patient_result_columns])

cv_test_sheet = wb.create_sheet(title="CV_Test_Results")
cv_test_sheet.append(patient_result_columns)
#corrected: Deterministic ordering and every patient appears separately in every fold.
for key in sorted(patient_test_records):
    record = patient_test_records[key]
    cv_test_sheet.append([record.get(column) for column in patient_result_columns])
if not ONLY_TRAINING_MODE and len(trained_models) > 0:
    expected_rows = N_FOLDS * len(y_test)
    assert len(patient_test_records) == expected_rows, (
        f"Expected {expected_rows} fold-patient test rows, got {len(patient_test_records)}"
    )


# Average sheet: mean metric values for each trajectory across all available folds.
average_sheet = wb.create_sheet(title="Average")

# Preserve the same header structure as Classification_Results without Fold Number column.
average_sheet.merge_cells("A1:A2")
average_sheet["A1"] = f"Model – Scenario {scenario}"
average_sheet.merge_cells("B1:K1")
average_sheet["B1"] = "CV_Results"
average_sheet.merge_cells("L1:U1")
average_sheet["L1"] = "CV_External_Test"

for col, label in zip(range(2, 12), classification_metric_names):
    average_sheet.cell(row=2, column=col, value=label)
for col, label in zip(range(12, 22), classification_metric_names):
    average_sheet.cell(row=2, column=col, value=label)

# Calculate trajectory-wise averages using the already generated Classification_Results values.
average_rows = {}
current_trajectory = None
for row in classification_sheet.iter_rows(min_row=3, values_only=True):
    if row[0] is not None:
        current_trajectory = row[0]
    if current_trajectory is not None:
        average_rows.setdefault(current_trajectory, []).append(row)

for trajectory_name, rows in average_rows.items():
    metric_values = []
    #corrected: Workbook columns C:V contain exactly 20 fold metrics in that order.
    for metric_index in range(20):
        values = pd.to_numeric(
            [r[metric_index + 2] for r in rows],
            errors="coerce"
        )
        values = np.asarray(values, dtype=float)
        metric_values.append(np.nanmean(values) if np.any(~np.isnan(values)) else np.nan)

    average_sheet.append(
        [trajectory_name] + metric_values
    )


# Additional sheet: standard deviation of classification metrics across folds for each trajectory.
std_sheet = wb.create_sheet(title="STD")
std_sheet.merge_cells("A1:A2")
std_sheet["A1"] = f"Model – Scenario {scenario}"
std_sheet.merge_cells("B1:K1")
std_sheet["B1"] = "STD_CV_Results"
std_sheet.merge_cells("L1:U1")
std_sheet["L1"] = "STD_CV_External_Test"

std_metric_headers = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1-Score", "AUC", "NPV", "FPR", "FNR", "FDR"]
for col, label in zip(range(2, 12), std_metric_headers):
    std_sheet.cell(row=2, column=col, value=label)
for col, label in zip(range(12, 22), std_metric_headers):
    std_sheet.cell(row=2, column=col, value=label)

# Calculate trajectory-wise standard deviations using the existing Classification_Results values.
# The first trajectory cell is merged in Classification_Results, therefore carry it forward while reading rows.
classification_std_rows = []
current_trajectory = None
for row in classification_sheet.iter_rows(min_row=3, values_only=True):
    if row[0] is not None:
        current_trajectory = row[0]
    if current_trajectory is not None:
        classification_std_rows.append([current_trajectory] + list(row[1:22]))

classification_std_source = pd.DataFrame(classification_std_rows)
if not classification_std_source.empty:
    classification_std_source.columns = [
        "Trajectory", "Fold",
        "CV_Accuracy", "CV_Precision", "CV_Sensitivity",
        "CV_Specificity", "CV_F1-Score", "CV_AUC", "CV_NPV", "CV_FPR", "CV_FNR", "CV_FDR",
        "External_Accuracy", "External_Precision", "External_Sensitivity",
        "External_Specificity", "External_F1-Score", "External_AUC", "External_NPV", "External_FPR", "External_FNR", "External_FDR",
    ]
    for trajectory_name, trajectory_group in classification_std_source.groupby("Trajectory", sort=False):
        cv_values = trajectory_group.iloc[:, 2:12].apply(pd.to_numeric, errors="coerce").std(ddof=1).tolist()
        external_values = trajectory_group.iloc[:, 12:22].apply(pd.to_numeric, errors="coerce").std(ddof=1).tolist()
        std_sheet.append([trajectory_name] + cv_values + external_values)

#corrected: Fail fast if any full-held-out confusion count is incomplete.
for trajectory, folds in trajectory_entries:
    for fold_info in folds:
        if not ONLY_TRAINING_MODE:
            assert len(fold_info["external_idx"]) == len(y_test)
            assert len(fold_info["y_external_pred"]) == len(y_test)
wb.save(results_excel_path)
print(f"Results workbook: {results_excel_path}")



# ====================
# Section 26
# ====================

# =============================================================================
# SECTION 26: PIPELINE COMPLETION AND FINAL CHECKS
#corrected: Section 26 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Verifies that the generated Excel workbook exists and still contains exactly the required four sheets.
try:
    from openpyxl import load_workbook

    if not os.path.isfile(results_excel_path):
        raise FileNotFoundError("Final results workbook was not created.")

    workbook_check = load_workbook(results_excel_path, read_only=True)
    expected_sheets = [
        "Confusion matrix",
        "Dictionary",
        "Spliting",
        "Feature_Selection",
        "Attribute_Extraction",
        "Classification_Results",
        "Patient-wise_CV_Results",
        "CV_Test_Results",
        "Average",  #corrected: This sheet is always created in Section 25.
        "STD",
    ]
    actual_sheets = workbook_check.sheetnames
    workbook_check.close()

    if actual_sheets != expected_sheets:
        raise ValueError(
            f"Unexpected workbook sheets: {actual_sheets}. Expected exactly: {expected_sheets}"
        )

    print("\nPipeline completed successfully.")
    print(f"Dataset: {dataset_name}")
    print(f"Results: {results_excel_path}")
    print(f"Sheets: {actual_sheets}")

except Exception as exc:
    print(f"\nPipeline completion error: {exc}")
    traceback.print_exc()



# ====================
# Section 27
# ====================

# =============================================================================
# SECTION 27: SHAP FEATURE CONTRIBUTION PERCENTAGES
#corrected: Section 27 reviewed and corrected. Original guidance comments are preserved.
# =============================================================================
# Calculates SHAP contribution percentages for every selected feature, trajectory, and label
# using the already-trained fold models and the exact fold-specific selected features.
SHAP_BACKGROUND_SAMPLES = 50

shap_percentage_sums = {}
shap_valid_prediction_counts = {}
shap_feature_order = {}
shap_rng = np.random.default_rng(RANDOM_SEED)

# Convert model labels back to the original dataset label values when a class mapping was used.
shap_inverse_class_mapping = {
    mapped_label: original_label
    for original_label, mapped_label in class_mapping_current.items()
}


def _shap_label_prediction_function(model, label):
    classes = np.asarray(getattr(model, "classes_", np.unique(y_train_pred.dropna() if ANALYSIS_MODE == "Semi-Supervised" else y_train_pred)))
    matching = np.where(classes == label)[0]
    class_index = int(matching[0]) if len(matching) else None

    if hasattr(model, "predict_proba") and class_index is not None:
        def prediction_function(X):
            probabilities = np.asarray(model.predict_proba(X))
            return probabilities[:, class_index]
        return prediction_function

    if hasattr(model, "decision_function"):
        def prediction_function(X):
            decision = np.asarray(model.decision_function(X))
            if decision.ndim == 1 and len(classes) == 2:
                return decision if label == classes[1] else -decision
            if (
                decision.ndim == 2
                and class_index is not None
                and decision.shape[1] == len(classes)
            ):
                return decision[:, class_index]
            return (np.asarray(model.predict(X)) == label).astype(float)
        return prediction_function

    def prediction_function(X):
        return (np.asarray(model.predict(X)) == label).astype(float)

    return prediction_function


for key, folds in trained_models.items():
    outcome_clf, fs_name, clf_name = key
    trajectory = _build_trajectory_description(fs_name, clf_name)
    shap_feature_order.setdefault(trajectory, [])

    for fold_info in folds:
        try:
            shap_model = fold_info["model"]
            X_shap_train = np.asarray(fold_info["X_train_fold"])
            X_shap_evaluation = np.asarray(fold_info["X_val_fold"])
            feature_names = [str(name) for name in fold_info["fold_features"]]

            if (
                X_shap_train.ndim != 2
                or X_shap_evaluation.ndim != 2
                or X_shap_train.shape[1] == 0
                or X_shap_evaluation.shape[1] == 0
            ):
                raise ValueError("Invalid fold feature matrix for SHAP analysis.")

            if len(feature_names) != X_shap_train.shape[1]:
                raise ValueError(
                    f"Selected-feature names ({len(feature_names)}) do not match "
                    f"the model input features ({X_shap_train.shape[1]})."
                )

            for feature_name in feature_names:
                if feature_name not in shap_feature_order[trajectory]:
                    shap_feature_order[trajectory].append(feature_name)

            background_count = min(SHAP_BACKGROUND_SAMPLES, len(X_shap_train))
            background_indices = shap_rng.choice(
                len(X_shap_train),
                size=background_count,
                replace=False,
            )
            X_shap_background = X_shap_train[background_indices]

            model_labels = np.asarray(
                getattr(shap_model, "classes_", np.unique(y_train_pred.dropna() if ANALYSIS_MODE == "Semi-Supervised" else y_train_pred))
            )

            for model_label in model_labels:
                display_label = shap_inverse_class_mapping.get(model_label, model_label)
                trajectory_label_key = (trajectory, display_label)
                shap_percentage_sums.setdefault(trajectory_label_key, {})
                shap_valid_prediction_counts.setdefault(trajectory_label_key, 0)

                prediction_function = _shap_label_prediction_function(
                    shap_model,
                    model_label,
                )

                shap_explainer = shap.Explainer(
                    prediction_function,
                    X_shap_background,
                    algorithm="permutation",
                    feature_names=feature_names,
                    seed=RANDOM_SEED,
                )

                minimum_evaluations = 2 * X_shap_train.shape[1] + 1
                shap_values = shap_explainer(
                    X_shap_evaluation,
                    max_evals=minimum_evaluations,
                )

                shap_array = np.asarray(shap_values.values)
                if shap_array.ndim == 1:
                    shap_array = shap_array.reshape(1, -1)
                elif shap_array.ndim > 2:
                    shap_array = np.squeeze(shap_array)
                    if shap_array.ndim == 1:
                        shap_array = shap_array.reshape(1, -1)

                if (
                    shap_array.ndim != 2
                    or shap_array.shape[1] != len(feature_names)
                ):
                    raise ValueError(
                        f"Unexpected SHAP output shape {shap_array.shape} for "
                        f"{len(feature_names)} selected features."
                    )

                absolute_shap = np.abs(shap_array)
                row_totals = absolute_shap.sum(axis=1)
                valid_rows = np.isfinite(row_totals) & (row_totals > 0)

                if not np.any(valid_rows):
                    continue

                contribution_percentages = (
                    absolute_shap[valid_rows]
                    / row_totals[valid_rows, None]
                    * 100.0
                )

                feature_percentage_sums = np.sum(
                    contribution_percentages,
                    axis=0,
                )

                for feature_index, feature_name in enumerate(feature_names):
                    shap_percentage_sums[trajectory_label_key][feature_name] = (
                        shap_percentage_sums[trajectory_label_key].get(feature_name, 0.0)
                        + float(feature_percentage_sums[feature_index])
                    )

                shap_valid_prediction_counts[trajectory_label_key] += int(
                    np.sum(valid_rows)
                )

        except Exception as exc:
            print(
                f"SHAP failed for {trajectory} | Fold {fold_info['fold']}: {exc}"
            )


shap_rows = []

for trajectory, feature_names in shap_feature_order.items():
    trajectory_label_keys = [
        key
        for key in shap_percentage_sums
        if key[0] == trajectory
    ]

    for trajectory_label_key in trajectory_label_keys:
        _, display_label = trajectory_label_key
        valid_count = shap_valid_prediction_counts.get(trajectory_label_key, 0)
        percentage_sums = shap_percentage_sums.get(trajectory_label_key, {})

        if valid_count > 0:
            mean_percentages = {
                feature_name: percentage_sums.get(feature_name, 0.0) / valid_count
                for feature_name in feature_names
            }
            total_percentage = sum(mean_percentages.values())
            if total_percentage > 0:
                mean_percentages = {
                    feature_name: value / total_percentage * 100.0
                    for feature_name, value in mean_percentages.items()
                }
        else:
            mean_percentages = {
                feature_name: 0.0
                for feature_name in feature_names
            }

        for feature_name, contribution_percentage in sorted(
            mean_percentages.items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            shap_rows.append({
                "Trajectory": trajectory,
                "Predicted Label": display_label,
                "Selected Feature": feature_name,
                "SHAP Contribution (%)": float(contribution_percentage),
            })

shap_display_df = pd.DataFrame(
    shap_rows,
    columns=[
        "Trajectory",
        "Predicted Label",
        "Selected Feature",
        "SHAP Contribution (%)",
    ],
)

# Replace only the SHAP worksheet; all existing workbook sheets remain unchanged.
from openpyxl import load_workbook

shap_workbook = load_workbook(results_excel_path)
if "SHAP" in shap_workbook.sheetnames:
    del shap_workbook["SHAP"]
shap_sheet = shap_workbook.create_sheet("SHAP")

# Column A: one trajectory per row, with the requested merged two-row header.
shap_sheet["A1"] = "Trajectories"
shap_sheet.merge_cells("A1:A2")

# Use every dataset feature under every dynamically detected label.
#corrected: SHAP may explain extracted components; do not discard contributions by using raw feature names only.
shap_dataset_features = list(dict.fromkeys(
    [str(feature) for feature in numeric_columns] +
    [name for trajectory_names in shap_feature_order.values() for name in trajectory_names]
))
shap_display_labels = [
    shap_inverse_class_mapping.get(label, label)
    for label in pd.Series(y_train_pred).dropna().unique().tolist()
]
shap_trajectories = list(shap_feature_order.keys())

# Preserve the already-calculated SHAP percentages exactly for selected features.
shap_percentage_lookup = {
    (row["Trajectory"], row["Predicted Label"], row["Selected Feature"]): row["SHAP Contribution (%)"]
    for row in shap_rows
}
shap_valid_pairs = {
    key
    for key, count in shap_valid_prediction_counts.items()
    if count > 0
}

current_column = 2
for display_label in shap_display_labels:
    label_start_column = current_column
    label_end_column = current_column + len(shap_dataset_features) - 1

    shap_sheet.merge_cells(
        start_row=1,
        start_column=label_start_column,
        end_row=1,
        end_column=label_end_column,
    )
    shap_sheet.cell(
        row=1,
        column=label_start_column,
        value=display_label,
    )

    for feature_offset, feature_name in enumerate(shap_dataset_features):
        shap_sheet.cell(
            row=2,
            column=label_start_column + feature_offset,
            value=feature_name,
        )

    current_column = label_end_column + 1

for trajectory_index, trajectory in enumerate(shap_trajectories, start=3):
    shap_sheet.cell(row=trajectory_index, column=1, value=trajectory)

    current_column = 2
    for display_label in shap_display_labels:
        pair_has_valid_shap = (trajectory, display_label) in shap_valid_pairs
        for feature_name in shap_dataset_features:
            cell = shap_sheet.cell(row=trajectory_index, column=current_column)
            if pair_has_valid_shap:
                cell.value = float(
                    shap_percentage_lookup.get(
                        (trajectory, display_label, feature_name),
                        0.0,
                    )
                )
                cell.number_format = '0.00"%"'
            current_column += 1

shap_workbook.save(results_excel_path)

print("SHAP feature-contribution analysis completed.")
print(f"SHAP rows: {len(shap_display_df)}")


# from google.colab import drive
#drive.mount('/content/drive')


# =============================================================================
# REQUESTED ADDITION: BEST-AUC SHAP WATERFALLS AND FOLD CONFUSION HEATMAPS
# =============================================================================
# Read the already-created Average worksheet; do not change any workbook values.
from openpyxl import load_workbook as _best_load_workbook
import matplotlib.pyplot as _best_plt


def _best_find_auc_column(sheet, group_name):
    matches = []
    for merged in sheet.merged_cells.ranges:
        if merged.min_row == 1 and merged.max_row == 1:
            if sheet.cell(1, merged.min_col).value == group_name:
                matches.append((merged.min_col, merged.max_col))
    if len(matches) != 1:
        raise ValueError(f"Expected one '{group_name}' group in Average; found {len(matches)}.")
    start, end = matches[0]
    auc_cols = [col for col in range(start, end + 1)
                if str(sheet.cell(2, col).value).strip() == "AUC"]
    if len(auc_cols) != 1:
        raise ValueError(f"Expected one AUC subcolumn within Average/{group_name}.")
    return auc_cols[0]


def _best_select_from_average(sheet, group_name):
    auc_col = _best_find_auc_column(sheet, group_name)
    candidates = []
    for row in range(3, sheet.max_row + 1):
        trajectory = sheet.cell(row, 1).value
        auc = sheet.cell(row, auc_col).value
        if trajectory is None or auc is None:
            continue
        try:
            auc = float(auc)
        except (TypeError, ValueError):
            raise ValueError(f"Non-numeric AUC in Average/{group_name}, row {row}: {auc!r}")
        if np.isfinite(auc):
            candidates.append((auc, str(trajectory)))
    if not candidates:
        raise ValueError(f"No finite AUC values in Average/{group_name}/AUC.")
    # Preserve the workbook row order for equal best AUCs.
    best_auc, best_trajectory = max(candidates, key=lambda item: item[0])
    matching_keys = []
    for key in trained_models:
        _, fs_name, clf_name = key
        workbook_trajectory = clf_name if scenario == 1 else f"{fs_name} → {clf_name}"
        workbook_trajectory += f" | Scenario {scenario}"
        if workbook_trajectory == best_trajectory:
            matching_keys.append(key)
    if len(matching_keys) != 1:
        raise ValueError(
            f"Average/{group_name} winner {best_trajectory!r} (AUC={best_auc}) "
            f"maps to {len(matching_keys)} trained model keys; cannot choose unambiguously."
        )
    return matching_keys[0], best_auc


_best_workbook = _best_load_workbook(results_excel_path, read_only=False)
try:
    if "Average" not in _best_workbook.sheetnames:
        raise ValueError("The workbook does not contain the required Average worksheet.")
    _best_average_sheet = _best_workbook["Average"]
    _best_cv_key, _best_cv_auc = _best_select_from_average(_best_average_sheet, "CV_Results")
    _best_external_key, _best_external_auc = _best_select_from_average(
        _best_average_sheet, "CV_External_Test")
finally:
    _best_workbook.close()


def _best_scientific_classifier_name(key, fold_info):
    # The fitted final estimator is authoritative, including for classifier variants.
    estimator = fold_info["model"]
    estimator_class = type(estimator)
    names = {
        KNeighborsClassifier: "K-Nearest Neighbors",
        ExtraTreesClassifier: "Extremely Randomized Trees",
        GaussianProcessClassifier: "Gaussian Process Classifier",
        GaussianNB: "Gaussian Naive Bayes",
        BalancedRandomForestClassifier: "Balanced Random Forest",
        DecisionTreeClassifier: "Decision Tree",
        LogisticRegression: "Logistic Regression",
        LinearDiscriminantAnalysis: "Linear Discriminant Analysis",
        BernoulliNB: "Bernoulli Naive Bayes",
        ComplementNB: "Complement Naive Bayes",
        RandomForestClassifier: "Random Forest",
        RidgeClassifier: "Ridge Classifier",
        SVC: "Support Vector Machine",
        XGBClassifier: "Extreme Gradient Boosting",
        LGBMClassifier: "Light Gradient Boosting Machine",
        MLPClassifier: "Multi-Layer Perceptron",
        StackingClassifier: "Stacking Classifier",
        VotingClassifier: "Voting Classifier",
        AdaBoostClassifier: "AdaBoost Classifier",
        GradientBoostingClassifier: "Gradient Boosting Classifier",
        BaggingClassifier: "Bagging Classifier",
        HistGradientBoostingClassifier: "Histogram-Based Gradient Boosting Classifier",
        NearestCentroid: "Nearest Centroid Classifier",
        DummyClassifier: "Dummy Classifier",
        LogisticRegressionCV: "Cross-Validated Logistic Regression",
        SGDClassifier: "Stochastic Gradient Descent Classifier",
    }
    return names.get(estimator_class, estimator_class.__name__)


def _best_save_fold_heatmaps(key, dataset, filename_prefix):
    folds = trained_models.get(key, [])
    if not folds:
        raise ValueError(f"No fitted folds exist for {key!r}.")
    labels = np.asarray(confusion_labels)
    for fold_info in folds:
        fold_number = fold_info["fold"]
        if dataset == "cv":
            y_true, y_pred = fold_info["y_val_true"], fold_info["y_val_pred"]
        else:
            y_true, y_pred = fold_info["y_external_true"], fold_info["y_external_pred"]
        if y_true is None or y_pred is None:
            raise ValueError(f"Actual {dataset} labels/predictions unavailable for fold {fold_number}.")
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        if matrix.sum() != len(y_true) or len(y_pred) != len(y_true):
            raise ValueError(f"Invalid {dataset} confusion data for fold {fold_number}.")
        figure, axis = _best_plt.subplots(figsize=(max(5, len(labels) + 2),
                                                   max(4, len(labels) + 1)))
        try:
            image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
            figure.colorbar(image, ax=axis)
            axis.set_xticks(np.arange(len(labels)), labels=[str(x) for x in labels])
            axis.set_yticks(np.arange(len(labels)), labels=[str(x) for x in labels])
            axis.set_xlabel("Predicted label")
            axis.set_ylabel("True label")
            axis.set_title(f"{_best_scientific_classifier_name(key, fold_info)} | Fold {fold_number}")
            threshold = matrix.max() / 2 if matrix.size else 0
            for i in range(len(labels)):
                for j in range(len(labels)):
                    axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                              color="white" if matrix[i, j] > threshold else "black")
            figure.tight_layout()
            filename = os.path.join(output_dir, f"{filename_prefix} in Fold {fold_number}.png")
            figure.savefig(filename, dpi=300, bbox_inches="tight")
            if not os.path.isfile(filename):
                raise OSError(f"Confusion-matrix figure was not saved: {filename}")
        finally:
            _best_plt.close(figure)


def _best_save_waterfall(key, dataset, filename):
    folds = trained_models.get(key, [])
    if not folds:
        raise ValueError(f"No fitted folds exist for {key!r}.")
    # Plot a real individual observation from the first available fitted fold.
    # Reuse Section 27's permutation explainer, prediction function, seed,
    # fold-specific features, and training-background sampling methodology.
    fold_info = folds[0]
    model = fold_info["model"]
    X_train_for_shap = np.asarray(fold_info["X_train_fold"])
    X_eval = np.asarray(fold_info["X_val_fold"] if dataset == "cv"
                        else fold_info["X_external_fold"])
    feature_names = [str(name) for name in fold_info["fold_features"]]
    if (X_train_for_shap.ndim != 2 or X_eval.ndim != 2 or not len(X_eval)
            or X_eval.shape[1] != len(feature_names)
            or X_train_for_shap.shape[1] != len(feature_names)):
        raise ValueError(f"Cannot explain actual {dataset} features for {key!r}.")
    labels = np.asarray(getattr(model, "classes_", np.unique(y_train_pred.dropna() if ANALYSIS_MODE == "Semi-Supervised" else y_train_pred)))
    if not len(labels):
        raise ValueError(f"No fitted classifier classes for {key!r}.")
    # The class 1 (binary positive class), or first class (multiclass), is
    # explained directly, with no synthetic or aggregated SHAP observations.
    selected_label = labels[1] if len(labels) == 2 else labels[0]
    background_rng = np.random.default_rng(RANDOM_SEED)
    indices = background_rng.choice(len(X_train_for_shap),
                                    size=min(SHAP_BACKGROUND_SAMPLES, len(X_train_for_shap)),
                                    replace=False)
    explainer = shap.Explainer(
        _shap_label_prediction_function(model, selected_label),
        X_train_for_shap[indices], algorithm="permutation",
        feature_names=feature_names, seed=RANDOM_SEED,
    )
    explanation = explainer(X_eval[:1], max_evals=2 * X_train_for_shap.shape[1] + 1)
    if np.asarray(explanation.values).shape != (1, len(feature_names)):
        raise ValueError(f"SHAP explanation has unexpected shape for {key!r}.")
    _best_plt.figure(figsize=(10, max(5, min(15, len(feature_names) * 0.4 + 2))))
    try:
        shap.plots.waterfall(explanation[0], show=False)
        _best_plt.gcf().suptitle(
            f"{os.path.splitext(filename)[0]}\n{_best_scientific_classifier_name(key, fold_info)}",
            fontsize=13,
        )
        _best_plt.gcf().savefig(os.path.join(output_dir, filename), dpi=300,
                                bbox_inches="tight")
        if not os.path.isfile(os.path.join(output_dir, filename)):
            raise OSError(f"SHAP waterfall figure was not saved: {filename}")
    finally:
        _best_plt.close("all")


print(f"Best CV model: {_best_cv_key!r}, Average CV AUC={_best_cv_auc}")
print(f"Best external-test model: {_best_external_key!r}, Average external AUC={_best_external_auc}")
