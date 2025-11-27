from src.models.mlr import MLRModel
from src.models.poisson import PoissonModel
from src.models.decision_tree import DecisionTreeModel
from src.models.xgboost import XGBoostModel

class ModelRouter:
    @staticmethod
    def get_model(model_name, **params):
        if model_name == "MLR":
            return MLRModel()
        elif model_name == "Poisson":
            return PoissonModel()
        elif model_name == "DecisionTree":
            return DecisionTreeModel(**params)
        elif model_name == "XGBoost":
            return XGBoostModel(**params)
        else:
            raise ValueError(f"Unsupported model: {model_name}")