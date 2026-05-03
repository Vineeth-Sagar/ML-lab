import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv('play_tennis - play_tennis.csv')

# Preprocessing: Convert strings to numbers
le = LabelEncoder()
df_encoded = df.apply(le.fit_transform)

X = df_encoded.iloc[:, :-1] # Features
y = df_encoded.iloc[:, -1]  # Target

# Train model
model = GaussianNB().fit(X, y)
preds = model.predict(X)

# Convert NumPy values to standard Python integers for clean printing
prediction_list = [int(x) for x in preds]
actual_list = [int(x) for x in y]

# Results
print("Transformed Data:")
print(df_encoded.to_string(index=False))
print("\nPrediction:", prediction_list)
print("Actual:    ", actual_list)
print(f"\nAccuracy: {accuracy_score(y, preds)*100:.2f}%")