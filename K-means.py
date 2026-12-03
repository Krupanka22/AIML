import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data

def kmeans(X, k, max_iter):

    
    centroids = X[:k].copy()

    for i in range(max_iter):

        clusters = []

        
        for x in X:
            distances = np.sqrt(np.sum((x - centroids)**2, axis=1))
            clusters.append(np.argmin(distances))

        clusters = np.array(clusters)

        
        new_centroids = []

        for j in range(k):
            points = X[clusters == j]

            if len(points) > 0:
                new_centroids.append(np.mean(points, axis=0))
            else:
                new_centroids.append(centroids[j])

        new_centroids = np.array(new_centroids)

        
        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    return clusters, centroids


clusters, centroids = kmeans(X, 3, 100)

print("Cluster labels:", clusters)
print("Centroids:\n", centroids)

for i in range(3):
    print("Cluster", i, ":", np.sum(clusters == i))