
from sklearn.model_selection import train_test_split
from src.models.base_model import BaseModel
from src.evaluation.evaluator import ModelEvaluator

class TrainTestPipeline:
    """
    Flow:
    Data -> Preprocessor -> TrainTestSplit -> Router -> Model -> Evaluation
    """

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.evaluator = ModelEvaluator()

    def run(self, X, y, model: BaseModel):
        X_train, X_test, y_train, y_test = train_test_split(
                                                X, y,
                                                test_size=self.test_size,
                                                random_state=self.random_state)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = self.evaluator.evaluate(y_test, y_pred, model.get_n_features())

        return {
            "model": model,
            "metrics": metrics,
            "y_test": y_test,
            "y_pred": y_pred
            }