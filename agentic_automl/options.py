"""Catalog and argument metadata, independent of training dependencies."""

CATALOG_DESCRIPTIONS = {
    "uci_seeds": "Wheat seed varieties from seven kernel measurements (UCI Seeds; opt-in network)",
    "digits": "Handwritten digits, 8×8 grayscale images",
    "wine": "Wine cultivar from laboratory measurements",
    "breast_cancer": "Wisconsin breast cancer classification research dataset",
}
OFFLINE_DATASETS = tuple(k for k in CATALOG_DESCRIPTIONS if k != "uci_seeds")
STRATEGIES = ("entropy", "critic", "random")
ESTIMATORS = ("logistic", "extra_trees", "rbf_svm", "hist_gradient")
