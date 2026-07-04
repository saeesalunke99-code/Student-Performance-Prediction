import os
import pandas as pd
from sklearn.linear_model import LinearRegression

# Get the project folder
base_dir = os.path.dirname(os.path.dirname(__file__))

# Path to the CSV file
csv_path = os.path.join(base_dir, "data", "student.csv")

# Load dataset
data = pd.read_csv(csv_path)

# Input and output
X = data[["StudyHours", "Attendance"]]
y = data["Score"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict
study_hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance (%): "))

prediction = model.predict([[study_hours, attendance]])

print("Predicted Score:", round(prediction[0], 2))


# ----------------------------
# Matplotlib Graph
# ----------------------------
import matplotlib.pyplot as plt

plt.scatter(data["StudyHours"], data["Score"], color="blue", label="Students")
plt.plot(data["StudyHours"], model.predict(X), color="red", label="Regression Line")

plt.title("Study Hours vs Score")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.legend()

plt.show()

