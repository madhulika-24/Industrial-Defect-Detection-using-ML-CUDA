from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
DATASETS = ["cashew", "capsules", "candle", "bottle", "leather"]
ML_METHODS = ["knn", "pca", "kmeans", "mahalanobis", "gmm", "one_class_svm", "isolation_forest"]
NORMALISE_LIGHT = {"leather"}
SEED = 42
