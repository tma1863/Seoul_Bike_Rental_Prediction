from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

class ModelEvaluator:
    """
    Now model-agnostic.
    Works for ANY regression model.
    """

    @staticmethod
    def rmse(y_true, y_pred):
        return np.sqrt(mean_squared_error(y_true, y_pred))

    @staticmethod
    def r2(y_true, y_pred):
        return r2_score(y_true, y_pred)

    @staticmethod
    def adj_r2(y_true, y_pred, n_features):
        r2 = r2_score(y_true, y_pred)
        n = len(y_true)
        return 1 - ((1 - r2) * (n - 1)) / (n - n_features - 1)


    def evaluate(self, y_true, y_pred, n_features):
        return {
            "rmse": self.rmse(y_true, y_pred),
            "r2": self.r2(y_true, y_pred),
            "adj_r2": self.adj_r2(y_true, y_pred, n_features)
            }