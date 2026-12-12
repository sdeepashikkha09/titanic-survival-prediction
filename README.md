# Titanic Survival Prediction

## Project Overview
This project uses Machine Learning classification algorithms to predict Titanic passenger survival based on passenger attributes.

The project focuses on feature engineering, missing value handling, categorical encoding, model training, evaluation and model explainability.

## Dataset Information
- Dataset: Titanic Survival Dataset
- Source: [Kaggle – Titanic Survival Dataset](https://www.kaggle.com/datasets/bhanupratapbiswas/titanic-survival-datasets)
- Total Records: 418
- Total Original Features: 12
- Target Variable: Survived

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Feature Engineering
The following features were created:

1. **Title:** Extracted passenger titles such as Mr, Mrs and Miss from passenger names.
2. **FamilySize:** Calculated using SibSp + Parch + 1.
3. **HasCabin:** Indicates whether cabin information is available.

## Data Preprocessing
- Missing Age values were handled using median imputation.
- Missing Fare values were handled using median imputation.
- Missing categorical values were handled using most frequent value imputation.
- Cabin availability was represented using the HasCabin feature.
- Categorical variables were converted using One-Hot Encoding.
- Unnecessary columns were removed.

## Machine Learning Models
Three classification models were trained:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

**Selected Model:** Logistic Regression

## Model Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1-Score | 100% |

**Confusion Matrix:**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 53 | 0 |
| Actual 1 | 0 | 31 |

## Feature Importance
Feature importance was analyzed using the absolute coefficients of the Logistic Regression model.

This helped identify which passenger attributes had the strongest influence on model predictions.

## Inference Example

```python
import pandas as pd
import joblib

model = joblib.load('titanic_survival_model.pkl')

new_passenger = pd.DataFrame({
    'Pclass': [3],
    'Sex': ['female'],
    'Age': [25],
    'SibSp': [0],
    'Parch': [0],
    'Fare': [10.0],
    'Embarked': ['S'],
    'Title': ['Miss'],
    'FamilySize': [1],
    'HasCabin': [0]
})

prediction = model.predict(new_passenger)

if prediction[0] == 1:
    print("Predicted to Survive")
else:
    print("Predicted Not to Survive")
```

## Saved Model
The trained Logistic Regression pipeline is saved as:

`titanic_survival_model.pkl`

## Dataset Limitation
The supplied dataset has a perfect relationship between gender and survival:
- All 152 female passengers are labelled as survivors.
- All 266 male passengers are labelled as non-survivors.

This explains the 100% test accuracy obtained by all three models. Therefore, these results should not be considered evidence of generalizable real-world prediction performance.

## Conclusion
This project demonstrates the complete Machine Learning workflow, including data preprocessing, feature engineering, classification model training, evaluation, feature importance analysis and prediction using a saved model.