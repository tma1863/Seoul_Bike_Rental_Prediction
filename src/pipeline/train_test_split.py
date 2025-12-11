from sklearn.model_selection import train_test_split as sk_train_test_split
import pandas as pd

class TrainTestSplitter:
    """
    Handle train-test splitting of the dataset.
    """
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state

    def split(self, X: pd.DataFrame, y: pd.Series):
        X_train, X_test, y_train, y_test = sk_train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return (
            X_train.reset_index(drop=True),
            X_test.reset_index(drop=True),
            y_train.reset_index(drop=True),
            y_test.reset_index(drop=True)
        )
    
    