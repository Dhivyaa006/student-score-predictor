# Student Score Predictor using Linear Regression

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Create dataset
# Study hours vs Scores
data = {
    "Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Scores": [35, 40, 50, 55, 65, 70, 75, 85, 90, 95]
}

df = pd.DataFrame(data)

# Step 2: Prepare input (X) and output (y)
X = df[["Hours"]]   # Independent variable
y = df["Scores"]    # Dependent variable

# Step 3: Create and train model
model = LinearRegression()
model.fit(X, y)

# Step 4: Predict score
hours = float(input("Enter study hours: "))
import pandas as pd

input_data = pd.DataFrame([[hours]], columns=["Hours"])
predicted_score = model.predict(input_data)

print(f"Predicted Score: {predicted_score[0]:.2f}")

# Step 5: Visualize the data and regression line
plt.scatter(X, y, label="Actual Data")
plt.plot(X, model.predict(X), label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Scores")
plt.title("Student Score Prediction")
plt.legend()
plt.show()

import matplotlib.pyplot as plt
plt.savefig("graph.png")