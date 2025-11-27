from src.preprocessing.preprocessing import DataPreprocessor
from src.pipeline.train_test_pipeline import TrainTestPipeline
from src.pipeline.model_router import ModelRouter
import pandas as pd

# Load data
data = pd.read_csv("data/processed/data.csv")
y = data["rented_bike_count"]
X = data.drop(columns=["rented_bike_count"])

# Identify numeric/categorical features
num_features = data.select_dtypes(include=["int64","float64"]).columns.tolist()
num_features.remove("rented_bike_count")
cat_features = data.select_dtypes(include=["object","category"]).columns.tolist()

# Preprocess
preprocessor = DataPreprocessor(num_features, cat_features)
preprocessor.build()
X_processed = preprocessor.fit_transform(X)

# Choose model
model = ModelRouter.get_model("MLR")

# Run pipeline
pipeline = TrainTestPipeline()
results = pipeline.run(X_processed, y, model)

print(results)
