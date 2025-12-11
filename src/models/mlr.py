import statsmodels.api as sm
import numpy as np
import pandas as pd

from src.feature_selection.forward_stepwise_selection import ForwardStepwiseSelector
from src.evaluation.evaluation import ModelEvaluator
from src.preprocessing.preprocessing import DataPreprocessor
from src.pipeline.train_test_split import TrainTestSplitter

class MLRModel():
    """
    Multiple Linear Regression Model using statsmodels' OLS.
    Implements Forward Stepwise Selection with early stopping based on adjusted R² improvement on training set.
    Fully OOP design with flexibility to extend to other model types in the future.
    """

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def run(self, X: pd.DataFrame, y: pd.Series, numeric_features: list, categorical_features: list) -> dict:
        # 1. Split data
        splitter = TrainTestSplitter(test_size=self.test_size, random_state=self.random_state)
        X_train, X_test, y_train, y_test = splitter.split(X, y)

        # 2. Run Forward Selection ONLY on training set
        selector = ForwardStepwiseSelector(numeric_features, categorical_features)
        ordered_predictors = selector.select(X_train, y_train)

        results_by_p = []
        evaluator = ModelEvaluator()
        threshold = 0.001
        best_result = None
        prev_adj_r2 = -np.inf

        # 3. Evaluate each p-model using adj_r2 on TEST SET
        for p in range(1, len(ordered_predictors) + 1):

            subset = ordered_predictors[:p]

            # preprocessing using only these predictors
            preprocessor = DataPreprocessor(numeric_features, categorical_features)
            preprocessor.build(subset)

            X_train_sub = X_train[subset]
            X_test_sub  = X_test[subset]

            X_train_trans = preprocessor.fit_transform(X_train_sub)
            X_test_trans  = preprocessor.transform(X_test_sub)

            feature_names = preprocessor.get_feature_names()

            X_train_df = pd.DataFrame(X_train_trans, columns=feature_names, index=y_train.index)
            X_test_df  = pd.DataFrame(X_test_trans,  columns=feature_names, index=y_test.index)

            # Fit OLS on training set
            model = sm.OLS(y_train, sm.add_constant(X_train_df)).fit()

            # Predict on test set
            y_pred_test = model.predict(sm.add_constant(X_test_df))

            # Compute adjusted R2 on TEST set
            metrics = evaluator.evaluate(y_test, y_pred_test, n_features=p)

            adj_r2 = metrics["adj_r2"]

            # improvement from previous step
            improvement = adj_r2 - prev_adj_r2
            print(f"p={p}: adj_r2={adj_r2:.4f}, improvement={improvement:.4f}")

            # stop rule
            if improvement < threshold and p > 1:
                print(f"Stopping early: improvement {improvement:.4f} < threshold {threshold}")
                break

            best_result = {
                "p": p,
                "subset": subset,
                "model": model,
                "metrics": metrics,
                "preprocessor": preprocessor
            }

            results_by_p.append(best_result)
            prev_adj_r2 = adj_r2

        if best_result is None:
#             # fallback if no model is selected
            return {
                "ordered_predictors": ordered_predictors,
                "all_results": [],
                "best_subset": None,
                "best_model": None,
                "best_metrics": None,
                "best_preprocessor": None
            }
        else: 
            return {
                "ordered_predictors": ordered_predictors,
                "all_results": results_by_p,
                "best_subset": best_result["subset"],
                "best_model": best_result["model"],
                "best_metrics": best_result["metrics"],
                "best_preprocessor": best_result["preprocessor"]
            }





        


    