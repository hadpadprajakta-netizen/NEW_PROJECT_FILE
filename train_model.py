import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

data = pd.read_csv("houses.csv")
print(data)

X = data[["size_sqft", "bedrooms", "location_score"]]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained!")

predictions = model.predict(X_test)
print("Predicted prices:", predictions)
print("Actual prices:", y_test.values)

error = mean_absolute_error(y_test, predictions)
print("Average error (MAE):", error)

plt.scatter(y_test, predictions)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.savefig("results_chart.png")
print("Chart saved as results_chart.png")