# from abc import ABC, abstractmethod
# from typing import Any, Optional
# import pandas as pd
# import numpy as np

# class BaseModel(ABC):
#     """
#     Abstract interface for machine learning models.
#     """

#     def __init__(self, preprocessor=None):
#         self.preprocessor = preprocessor
#         self.model: Optional[Any] = None
#         self.results: Optional[dict] = None

#     @abstractmethod
#     def train(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series):
#         pass

#     @abstractmethod
#     def predict(self, X_test: pd.DataFrame) -> np.ndarray:
#         pass

#     @abstractmethod
#     def evaluate(self, y_true: pd.Series, y_pred: np.ndarray) -> dict:
#         pass

#     @abstractmethod
#     def get_results(self) -> dict:
#         pass