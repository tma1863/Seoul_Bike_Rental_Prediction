# from sklearn.tree import DecisionTreeRegressor
# from src.models.base_model import BaseModel

# class DecisionTreeModel(BaseModel):

#     def __init__(self, **params):
#         self.model = DecisionTreeRegressor(**params)
#         self.n_features = None

#     def fit(self, X_train, y_train):
#         self.model.fit(X_train, y_train)
#         self.n_features = X_train.shape[1]
#         return self

#     def predict(self, X_test):
#         return self.model.predict(X_test)

#     def get_n_features(self):
#         return self.n_features