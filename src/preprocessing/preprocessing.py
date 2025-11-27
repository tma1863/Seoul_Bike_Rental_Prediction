from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
import pandas as pd

class DataPreprocessor:
    """
    Encapsulates all the operations that prepare for the input data into a ready-to-fit form.
    Stores feature names, builds the ColumnTransformer, and applies transformations.
    """

    def __init__(self, numeric_features, categorical_features, drop_first=True, scale_numeric=True):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.drop_first = drop_first
        self.scale_numeric = scale_numeric
        self.preprocessor = None

    def build(self, selected_predictors=None):
        """
        Create the ColumnTransformer for the selected predictors only.
        The transformer will scale numeric selected predictors and one-hot encode selected categorical predictors.
        """
        num_feats = [f for f in self.numeric_features if selected_predictors is None or f in selected_predictors]
        cat_feats = [f for f in self.categorical_features if selected_predictors is None or f in selected_predictors]
        transformers = []

        if self.scale_numeric and num_feats:
            transformers.append(("num", StandardScaler(), num_feats))
        if cat_feats:
            transformers.append(("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_feats))

        self.preprocessor = ColumnTransformer(transformers, remainder="drop")
        return self.preprocessor

    def fit_transform(self, X_train):
        return self.preprocessor.fit_transform(X_train)

    def transform(self, X_test):
        return self.preprocessor.transform(X_test)

    def get_feature_names(self):
        """
        This is sklearn methos, it provides the list of the new, resulting feature names so you can easily associate the processed data array with its corresponding labels.
        """
        return self.preprocessor.get_feature_names_out()