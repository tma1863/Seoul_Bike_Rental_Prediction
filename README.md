# Seoul Bike Rental Demand Prediction

### *A Machine Learning Regression Study on Seoul Public Bike System (Ddareungi)*

This project builds predictive models to forecast **hourly bike rental demand** for the **Seoul Public Bike Sharing system (Ddareungi)** using statistical and machine-learning regression techniques.
The objective is to support **operational decision-making**, including fleet redistribution, resource allocation, and demand anticipation.

---

## Project Description

Public bike sharing systems have become an essential component of sustainable urban mobility. However, maintaining optimal bike distribution across stations is challenging due to:

* **Bike shortages** in high-demand areas
* **Bike surplus** in low-demand areas
* **Operational inefficiency** and increased rebalancing costs

This study aims to:

1. Build robust regression models for predicting hourly bike rental count.
2. Identify key factors influencing bike demand.
3. Compare the performance and interpretability of linear vs non-linear approaches.
4. Analyze the statistical validity of linear regression assumptions.

The analysis is centered around the dataset **SeoulBikeData.csv**, which contains **1 year of hourly rental data** (Dec-2017 to Nov-2018).

---

## Features

### End-to-End Machine Learning Pipeline

* Exploratory Data Analysis (EDA) with statistical summaries and visualizations
* Data preprocessing with numerical/categorical transformers
* Feature selection using **Forward Stepwise Selection**
* Multiple model training and evaluation
* Statistical diagnostics for linear regression

### Regression Models Implemented

* **Multiple Linear Regression (MLR)** using OLS
* **Forward Stepwise Subset Selection** improving interpretability
* **Poisson Regression**
* **Decision Tree Regressor**
* **XGBoost Regressor**

### Comprehensive Statistical Testing Assumptions

* Linearity
* Homoscedasticity
* Multicollinearity (VIF)
* Normality of residuals (Q-Q plot)
* Autocorrelation (Durbin-Watson, ACF plot)

### Automated Model Evaluation

* RMSE
* MAE
* R²
* Adjusted R²
* Early stopping based on Adjusted R² improvement

---

## Project Architecture & Folder Structure

```
project/
│
├── data/
│   └── SeoulBikeData.csv
│
├── src/
│   ├── preprocessing/
│   │     └── preprocessing.py
│   ├── feature_selection/
│   │     └── forward_stepwise_selection.py
│   ├── models/
│   │     ├── base_model.py
│   │     └── mlr.py                # MLRModel (with forward selection + OLS)
│   ├── evaluation/
│   │     └── evaluation.py
│   └── utils/
│         └── ...
│
├── notebooks/
│   └── eda.ipynb
│   └── modeling.ipynb
│
├── report/
│   └── report.pdf                   # Full academic report
│
└── README.md                        # This file
```

---

## Input & Output Data

### **Input Dataset**: *SeoulBikeData.csv*

* Temporal features (Date, Hour)
* Weather conditions: Temperature, Humidity, Wind Speed, Visibility
* Environmental factors: Rainfall, Snowfall, Solar Radiation
* Categorical information: Season, Holiday, Functioning Day

### **Target Variable**

* `rented_bike_count` → number of bikes rented in each hour.

### **Model Outputs**

* Predicted hourly bike rentals
* Chosen best predictor subset
* Model performance metrics
* Diagnostic plots (residual plots, Q-Q plot, ACF)
* Feature importance (for tree-based and boosting models)

---

## Model Implementation Workflow

### **1. Data Preprocessing**

* Handling missing values
* Min-max scaling for numerical features
* One-hot encoding for categorical features
* Building preprocessing pipelines with `DataPreprocessor`

### **2. Forward Stepwise Selection**

The system automatically:

* Trains a model with 1 predictor
* Trains a model with 2 predictors
* ...
* Stops early when performance improvement < threshold

### **3. Model Training & Testing**

Each subset is evaluated on the **test set** using adjusted R².

### **4. Regression Diagnostics**

For the best MLR model:

* Residual vs Fitted
* Q-Q Plot
* VIF
* Autocorrelation (DW + ACF)

### **5. Benchmarking**

Compare MLR with:

* Poisson Regression
* Decision Tree Regression
* XGBoost Regression

---

## 🛠 How to Run the Project

### **1. Clone the repository**

```bash
git clone https://github.com/<your-username>/seoul-bike-demand.git
cd seoul-bike-demand
```

### **2. Install dependencies**

```bash
pip install -r requirements.txt
```

### **3. Run exploratory analysis**

```bash
jupyter notebook notebooks/eda.ipynb
```

### **4. Train the MLR model**

```python
from src.models.mlr import MLRModel
from src.preprocessing.preprocessing import DataPreprocessor

model = MLRModel(
    numeric_features=[...],
    categorical_features=[...]
)

model.train(X_train, y_train, X_test, y_test)
predictions = model.predict(X_test)
model.evaluate(y_test, predictions)
```
---

## 📝 Conclusion

This project provides:

* A complete statistical and machine-learning pipeline
* A robust implementation of Multiple Linear Regression with formal assumption checking
* A benchmarking framework against non-linear models
* Practical insights for improving bike redistribution efficiency in Seoul

The study demonstrates that while MLR offers interpretability, non-linear models (like XGBoost) generally achieve higher predictive accuracy due to the complex relationships in hourly bike demand.

