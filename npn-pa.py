import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('WineQT - WineQT.csv')
df = df.sort_values(by='alcohol')
X = df['alcohol'].values
y = df['quality'].values

def lwr_prediction(x_eval, X, y, tau):
    # Add bias term
    X_mat = np.c_[np.ones(len(X)), X]
    x_eval_vec = np.array([1, x_eval])
    
    # Calculate weights using a very small tau to match the jagged reference image
    weights = np.exp(-np.sum((X_mat - x_eval_vec)**2, axis=1) / (2 * tau**2))
    W = np.diag(weights)
    
    # Normal Equation with pseudo-inverse to handle local singular matrices
    xtwx = X_mat.T @ W @ X_mat
    theta = np.linalg.pinv(xtwx) @ (X_mat.T @ W @ y)
    
    return x_eval_vec @ theta

# Apply to all data points
tau = 0.02
ypred = np.array([lwr_prediction(x, X, y, tau) for x in X])

# Metrics
mse = np.mean((y - ypred)**2)

# Visualization to match reference image style
plt.figure(figsize=(10, 5))
plt.scatter(X, y, color='tab:blue', label='Actual', s=30)
plt.plot(X, ypred, color='tab:blue', label='Predicted', linewidth=1.5)
plt.title('LWR with wine Dataset')
plt.xlabel('Alcohol')
plt.ylabel('Quality')
plt.legend(loc='upper left')
plt.show()

print(f"Mean squared error : {mse:.4f}")