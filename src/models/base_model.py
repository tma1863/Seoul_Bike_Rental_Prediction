from abc import ABC, abstractmethod

class BaseModel(ABC):
    """
    Abstract base class for all models (MLR, Poisson, Decision Tree, XGBoost)
    Ensures a unified API for the TrainTestPipeline.
    """

    @abstractmethod
    def fit(self, X_train, y_train):
        pass

    @abstractmethod
    def predict(self, X_test):
        pass

    @abstractmethod
    def get_n_features(self):
        pass