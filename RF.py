import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# 1. Load and split data
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

# 2. Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
y_pred = rf.predict(X_test)

# 3. Model Evaluation
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=iris.target_names)}")
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")

# 4. User Input for Prediction
print("Enter measurements to predict Iris species:")
sl = float(input("Sepal length: "))
sw = float(input("Sepal width: "))
pl = float(input("Petal length: "))
pw = float(input("Petal width: "))

user_input = np.array([[sl, sw, pl, pw]])
prediction = rf.predict(user_input)
print(f"\nInput: {user_input[0]}")
print(f"Predicted Iris species: {iris.target_names[prediction[0]]}")