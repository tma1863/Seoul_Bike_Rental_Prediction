import statsmodels.api as sm
import numpy as np
import pandas as pd
from src.preprocessing.preprocessing import DataPreprocessor

class ForwardStepwiseSelector:
    """
    Perform greedy forward stepwise selection on X_train/y_train.
    Selection criterion: minimize training RSS when adding a variable.
    """

    def __init__(self, numeric_features, categorical_features, pmax=None):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.pmax = pmax
        self.selected_subsets = []
        self.history = [] # stores (step, predictor_add, rss)

    def _fit_ols(self, X_trans, y, feature_names):
        """
        Fit OLS and preserve feature names from preprocessor.
        """
        X_df = sm.add_constant(pd.DataFrame(X_trans, columns=feature_names, index=y.index))
        model = sm.OLS(y, X_df).fit()
        return model

    def _rss(self, model) -> float:
        """
        Calculate the RSS for a given model.
        """
        return np.sum(model.resid ** 2)

    def select(self, X, y) -> list[list[str]]:
        """
        Perform greedy forward stepwise selection on X/y.
        Returns:
        - selected_subsets: list of lists, where selected_subsets[p-1] is the list of predictors chosen for size p.
        """
        candidates = list(X.columns)
        self.pmax = self.pmax or len(candidates)
        best_rss = np.inf

        while len(self.selected_subsets) < self.pmax:
            scores = []
            for c in candidates:
                if c in self.selected_subsets:
                    continue
                predictors = self.selected_subsets + [c]
                preprocessor = DataPreprocessor(self.numeric_features, self.categorical_features)
                preprocessor.build(predictors)
                X_trans = preprocessor.fit_transform(X[predictors])
                model = self._fit_ols(X_trans, y, preprocessor.get_feature_names())
                rss = self._rss(model)
                scores.append((c, rss))
            if not scores:
                break

            best_candidate, best_rss_new = min(scores, key=lambda x: x[1])
            if best_rss_new < best_rss:
                best_rss = best_rss_new
                self.selected_subsets.append(best_candidate)
                self.history.append((len(self.selected_subsets), best_candidate, best_rss))
            else:
                break
        return self.selected_subsets