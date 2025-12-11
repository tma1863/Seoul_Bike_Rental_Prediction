# from typing import Dict, Any
# import pandas as pd
# from src.models.mlr import MLRModel
# from src.evaluation.evaluation import ModelEvaluator
# from src.preprocessing.preprocessing import DataPreprocessor
# from src.pipeline.train_test_split import TrainTestSplitter


# class BikeRentalPredictionPipeline:
#     """
#     Complete pipeline: preprocessing, train-test split, model selection,
#     optional forward stepwise feature selection, training, and evaluation.
#     """

#     def __init__(
#         self,
#         numeric_features=None,
#         categorical_features=None,
#         model_router: str = "MLR",
#         test_size: float = 0.2,
#         random_state: int = 42,
#         use_feature_selection: bool = False,
#         threshold: float = 0.001
#     ):
#         self.numeric_features = numeric_features or []
#         self.categorical_features = categorical_features or []
#         self.model_router = model_router
#         self.test_size = test_size
#         self.random_state = random_state
#         self.use_feature_selection = use_feature_selection
#         self.threshold = threshold

#         self.model: MLRModel | None = None
#         self.evaluator = ModelEvaluator()
#         self.preprocessor: DataPreprocessor | None = None
#         self.splitter = TrainTestSplitter(test_size=test_size, random_state=random_state)

#     # -------------------- Pipeline Steps --------------------
#     def preprocess(self, X: pd.DataFrame, selected_features=None) -> tuple[pd.DataFrame, DataPreprocessor]:
#         """
#         Build preprocessor and transform X. Optionally limit to selected_features.
#         Returns transformed X and the fitted preprocessor.
#         """
#         preprocessor = DataPreprocessor(
#             numeric_features=self.numeric_features,
#             categorical_features=self.categorical_features
#         )
#         preprocessor.build(selected_features)
#         X_trans = preprocessor.fit_transform(X[selected_features] if selected_features else X)
#         feature_names = preprocessor.get_feature_names()
#         X_df = pd.DataFrame(X_trans, columns=feature_names, index=X.index)
#         return X_df, preprocessor


#     def split(self, X: pd.DataFrame, y: pd.Series):
#         """
#         Split X and y into train and test sets using TrainTestSplitter.
#         """
#         return self.splitter.split(X, y)

#     def select_model(self):
#         """
#         Instantiate the chosen model based on the router.
#         Currently supports only MLRModel.
#         """
#         if self.model_router == "MLR":
#             self.model = MLRModel(
#                 numeric_features=self.numeric_features,
#                 categorical_features=self.categorical_features,
#                 test_size=self.test_size,
#                 random_state=self.random_state,
#                 threshold=self.threshold
#             )
#         else:
#             raise ValueError(f"Unknown model_router: {self.model_router}")

#     # -------------------- Run Pipeline --------------------

#     def run(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
#         """
#         Run the full pipeline: preprocessing, train-test split, model training, evaluation.
#         """
#         # Split data
#         X_train, X_test, y_train, y_test = self.split(X, y)

#         # Preprocessing
#         selected_features = None
#         if self.use_feature_selection:
#             # initially use all features; MLRModel will handle forward selection internally
#             selected_features = self.numeric_features + self.categorical_features

#         X_train_prep, preprocessor = self.preprocess(X_train, selected_features)
#         X_test_trans = preprocessor.transform(X_test[selected_features] if selected_features else X_test)
#         X_test_prep = pd.DataFrame(
#             X_test_trans,
#             columns=preprocessor.get_feature_names(),  # guaranteed not None
#             index=X_test.index
#         )

#         # Model selection and training
#         self.select_model()
#         if self.model is None:
#             raise RuntimeError("Model not initialized. Call select_model() first.")

#         # MLRModel expects X_train, X_test, y_train, y_test
#         self.model.train(X_train_prep, y_train, X_test_prep, y_test)

#         # Predict
#         y_pred = self.model.predict(X_test_prep)

#         # Evaluate
#         metrics = self.model.evaluate(y_test, y_pred)
#         metrics["n_features"] = len(self.model.best_subset)

#         return metrics
