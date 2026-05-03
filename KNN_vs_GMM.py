import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# Load and scale
df = pd.read_csv('wine-clustering - wine-clustering.csv')
X = StandardScaler().fit_transform(df)
pca_data = PCA(2).fit_transform(X)

print("Finding best K...")
scores = {k: silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit_predict(X)) for k in range(2, 7)}
for k, s in scores.items(): print(f"K={k}, silhouette score = {s:.4f}")

best_k = max(scores, key=scores.get)
print(f"\nBest K value : {best_k}")

# Clustering
km_labels = KMeans(best_k, n_init=10, random_state=42).fit_predict(X)
gmm_labels = GaussianMixture(best_k, random_state=42).fit_predict(X)

print(f"\nFinal comparison:\nK-mean silhouette score: {silhouette_score(X, km_labels):.4f}")
print(f"GMM silhouette score : {silhouette_score(X, gmm_labels):.4f}")

# Plot
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for i, (l, t, c) in enumerate([(km_labels, 'K-Means', 'viridis'), (gmm_labels, 'EM (GMM)', 'magma')]):
    ax[i].scatter(pca_data[:,0], pca_data[:,1], c=l, cmap=c)
    ax[i].set_title(f'{t} (K={best_k})')
plt.show()