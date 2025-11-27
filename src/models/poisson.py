import statsmodels.api as sm
from src.models.base_model import BaseModel

class PoissonModel(BaseModel):

    def __init__(self):
        super().__init__()
        self.model = None
        self.n_features = None

    def fit(self, X_train, y_train):
        self.n_features = X_train.shape[1]
        X_const = sm.add_constant(X_train)
        self.model = sm.GLM(y_train, X_const, family=sm.families.Poisson()).fit()
        return self

    def predict(self, X_test):
        X_const = sm.add_constant(X_test)
        return self.model.predict(X_const)

    def get_n_features(self):
        return self.n_features