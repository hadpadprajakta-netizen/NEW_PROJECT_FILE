\# House Price Predictor



A simple machine learning project that predicts house prices based on size, number of bedrooms, and a location score, using Linear Regression.



Built as a learning project to practice the full ML workflow end-to-end: loading data, splitting it for training/testing, training a model, evaluating it, and visualizing the results.



\## What it does



Given a house's:

\- Size (square feet)

\- Number of bedrooms

\- Location score (1–10)



The model predicts its price.



\## How it works



1\. \*\*Load the data\*\* — a small dataset of 15 houses (`houses.csv`), with size, bedrooms, location score, and actual price.

2\. \*\*Split into features and target\*\* — `X` (size, bedrooms, location score) is what the model learns from; `y` (price) is what it's trying to predict.

3\. \*\*Train/test split\*\* — 80% of the data trains the model, 20% is held back to test it on houses it has never seen, so the evaluation is honest.

4\. \*\*Train a Linear Regression model\*\* — using scikit-learn, the model learns the relationship between the inputs and price.

5\. \*\*Evaluate\*\* — predictions on the test set are compared to actual prices using Mean Absolute Error (MAE).

6\. \*\*Visualize\*\* — a scatter plot of predicted vs. actual prices, with a red line showing what a perfect prediction would look like.



\## Results



On this dataset, the model achieved a \*\*Mean Absolute Error of \~$4,258\*\* on the test set — meaning its price predictions were off by about $4,258 on average, for houses ranging from $95,000 to $420,000.



!\[Actual vs Predicted Prices](results\_chart.png)



\## Tech used



\- Python

\- pandas (data loading/handling)

\- scikit-learn (train/test split, Linear Regression, evaluation metrics)

\- matplotlib (visualization)



\## How to run it



```bash

pip install pandas scikit-learn matplotlib

python train\_model.py

```



\## What I'd improve next



\- Use a larger, real-world dataset instead of a small handmade one

\- Try other models (e.g. Random Forest, XGBoost) and compare performance

\- Add more evaluation metrics (RMSE, R²) alongside MAE

\- Add cross-validation instead of a single train/test split

