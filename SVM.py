import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('/content/wine-clustering - wine-clustering.csv')

# Defining features and target (Assuming first column is the label for classification)
X = df.iloc[:, 1:] 
y = df.iloc[:, 0].astype(int) 

# Split into Training (70%), Validation (15%), and Testing (15%)
X_train, X_rem, y_train, y_rem = train_test_split(X, y, train_size=0.7, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_rem, y_rem, test_size=0.5, random_state=42)

# Scaling (Standardization) is required for SVM performance
sc = StandardScaler()
X_train, X_val, X_test = sc.fit_transform(X_train), sc.transform(X_val), sc.transform(X_test)

# SVM Model
model = SVC(kernel='linear').fit(X_train, y_train)

# Accuracy & CV
cv_s = cross_val_score(model, X_train, y_train, cv=5)
v_acc = accuracy_score(y_val, model.predict(X_val))
t_acc = accuracy_score(y_test, model.predict(X_test))

print(f"Training size: {len(X_train)}\nValidation size: {len(X_val)}\nTesting size: {len(X_test)}")
print(f"Validation accuracy: {v_acc*100:.2f}%\nTesting accuracy: {t_acc*100:.2f}%")
print(f"\nClassification report:\n{classification_report(y_test, model.predict(X_test))}")
print(f"Cross validation scores: {cv_s}\nAvg cross validation score: {np.mean(cv_s):.4f}")