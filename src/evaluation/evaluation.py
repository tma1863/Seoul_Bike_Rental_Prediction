from sklearn.metrics import r2_score
import numpy as np

class ModelEvaluator:
    """
    This class purely for evaluation metrics and performance summaries.
    """

    @staticmethod
    def rmse(y_true, y_pred):
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def adj_r2(y_true, y_pred, n_features):
        r2 = r2_score(y_true, y_pred)
        n = len(y_true)
        return 1 - ((1 - r2) * (n - 1)) / (n - n_features - 1)

    def evaluate(self, y_true, y_pred, n_features):
        return {
            "rmse": self.rmse(y_true, y_pred),
            "adj_r2": self.adj_r2(y_true, y_pred, n_features)
        }