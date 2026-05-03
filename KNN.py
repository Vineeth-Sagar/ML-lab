import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report

# Setup data and model
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)
knn = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)

# User Input
print("Enter sample details:")
sl = float(input("Sepal Length: "))
sw = float(input("Sepal Width: "))
pl = float(input("Petal Length: "))
pw = float(input("Petal Width: "))

# Prediction and Stats
user_input = np.array([[sl, sw, pl, pw]])
user_pred = knn.predict(user_input)[0]
test_preds = knn.predict(X_test)
correct = (test_preds == y_test).sum()

print(f"\nInput: {user_input[0]}")
print(f"Predicted Species: {iris.target_names[user_pred]}")
print("-" * 30)
print(f"Total test samples: {len(y_test)}")
print(f"Correct: {correct}")
print(f"Wrong: {len(y_test) - correct}")
print(f"Accuracy: {(correct/len(y_test))*100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, test_preds))
print("\nClassification Report:\n", classification_report(y_test, test_preds, target_names=iris.target_names))