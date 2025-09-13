import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Tiny dataset with two obvious groups
X = np.array([
    [1, 1], [1, 2], [2, 1],  # left cluster
    [8, 8], [8, 9], [9, 8]   # right cluster
], dtype=float)

# Fit KMeans with K=2
kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=0)
labels = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_
inertia = kmeans.inertia_
sil = silhouette_score(X, labels)

# Plot
fig, ax = plt.subplots(figsize=(6, 6))

# Color map for two clusters
colors = np.array(["#1f77b4", "#ff7f0e"])  # blue, orange
ax.scatter(X[:, 0], X[:, 1], c=colors[labels], s=120, edgecolor="white", linewidth=1.0)

# Plot centroids
ax.scatter(centroids[:, 0], centroids[:, 1], c="black", s=300, marker="*", label="Centroids")

# Aesthetics
ax.set_title(f"K-means Clustering (K=2)\nInertia: {inertia:.2f}, Silhouette: {sil:.2f}")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.grid(True, alpha=0.3)
ax.legend()

output_path = "/workspace/kmeans_plot.png"
plt.tight_layout()
plt.savefig(output_path, dpi=160)
print(f"Saved plot to {output_path}")