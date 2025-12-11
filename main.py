import pandas as pd
from src.models.mlr import MLRModel

data = pd.read_csv("data/processed/data.csv")

# Target and features
y = data["rented_bike_count"]
X = data.drop(columns=["rented_bike_count"])

# Identify numeric and categorical features
num_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

router = "MLR"

if router != "MLR":
    raise ValueError(f"Unsupported model router: {router}")
else:
    model = MLRModel(test_size=0.2, random_state=42)
    results = model.run(X, y, numeric_features=num_features, categorical_features=cat_features)

    print("\n=== Train–Test Split Forward Selection Results ===")
    print("Forward order of predictors:", results["ordered_predictors"])
    print("Best subset:", results["best_subset"])
    print("Test-set RMSE:", results["best_metrics"]["rmse"])
    print("Test-set Adj R2:", results["best_metrics"]["adj_r2"])
    print("\n=== Final Model Summary ===")
    print(results["best_model"].summary())
