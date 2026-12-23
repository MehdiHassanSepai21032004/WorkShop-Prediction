**Weekly Store Revenue Prediction Using Multiple Linear Regression**

Project Overview

This project focuses on predicting weekly store revenue using Multiple Linear Regression, a supervised machine learning algorithm. It analyses the relationship between advertising expenditure, customer footfall, and competitor count to estimate store revenue.

The project uses Python-based data analysis, visualization, model training, and evaluation techniques to develop a regression model for revenue prediction.

Dataset Description

The dataset, workshop_predicting_weekly_store_revenue_6000.csv, contains 6,000 records and six variables.

Feature

Description

Store_ID

Unique store identification number

Week

Week identifier

Ad_Spend

Advertising expenditure

Footfall

Number of customers visiting the store

Competitor_Count

Number of competing stores

Revenue

Weekly store revenue (target variable)

Project Objectives

Explore and understand weekly store revenue data.

Identify relationships between store-related variables and revenue.

Visualize relationships using statistical plots.

Develop a Multiple Linear Regression model.

Evaluate model performance using the testing dataset.

Interpret regression coefficients and the model intercept.

Technologies and Libraries

The project uses the following Python libraries:

Python – Programming language.

Pandas – Data manipulation and analysis.

Matplotlib – Data visualization.

Seaborn – Statistical visualization.

Scikit-learn – Machine learning and model evaluation.

Methodology

1. Data Loading

Import the CSV dataset using Pandas.

2. Exploratory Data Analysis (EDA)

Use Seaborn's pairplot and scatterplots to investigate relationships and distributions among numerical variables.

3. Feature Selection

Select the following independent variables:

Ad_Spend

Footfall

Competitor_Count

The target variable is Revenue.

Store_ID and Week are excluded from the initial regression model.

4. Train-Test Split

Divide the dataset into:

Training set: 80% (4,800 records)

Testing set: 20% (1,200 records)

A random state of 42 is used to ensure reproducibility.

5. Model Development

Train a Multiple Linear Regression model using Scikit-learn.

The regression equation is:

[
Revenue = \beta_0 + \beta_1(Ad_Spend)
]

[
+\beta_2(Footfall)+\beta_3(Competitor_Count)
]

Where:

β₀ represents the intercept.

β₁, β₂ and β₃ represent the regression coefficients.

6. Model Evaluation

Evaluate the model using the R² score on the testing dataset.

The regression intercept and coefficients are also extracted to understand the contribution of individual predictors.

Python Implementation

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
dataset = pd.read_csv("workshop_predicting_weekly_store_revenue_6000.csv")

# Feature selection
x = dataset.drop(["Store_ID", "Week", "Revenue"], axis=1)
y = dataset["Revenue"]

# Exploratory data analysis
sns.pairplot(data=dataset)
plt.show()

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Initialize model
lr = LinearRegression()

# Train model
lr.fit(x_train, y_train)

# Model evaluation
print("R2 Score:", lr.score(x_test, y_test))

# Model parameters
print("Intercept:", lr.intercept_)
print("Coefficients:", lr.coef_)

Project Structure

Weekly-Store-Revenue-Prediction/
│
├── workshop_predicting_weekly_store_revenue_6000.csv
├── weekly_store_revenue_prediction.py
├── README.md
│
└── outputs/
    └── visualizations/

Key Learning Outcomes

Understanding supervised machine learning.

Implementing Multiple Linear Regression.

Performing exploratory data analysis.

Selecting independent and dependent variables.

Understanding training and testing datasets.

Interpreting regression coefficients and intercepts.

Evaluating regression model performance.

Future Improvements

Evaluate the model using MAE, MSE, and RMSE.

Perform residual analysis.

Investigate multicollinearity among predictor variables.

Compare Linear Regression with Random Forest and other regression algorithms.

Incorporate time-based features for improved weekly revenue forecasting.

Explore cross-validation and hyperparameter evaluation where applicable.

Conclusion

This project demonstrates the application of Multiple Linear Regression for weekly store revenue prediction. By examining advertising expenditure, customer footfall, and competitor count, the model provides a framework for understanding factors associated with store revenue.

The project also demonstrates a complete introductory machine learning workflow, from data exploration and preprocessing to model development and evaluation.
