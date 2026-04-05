import numpy as np

class KMeans:
    def __init__(self, K=3, max_iters=100):
        self.K = K
        self.max_iters = max_iters
        self.centroids = []

    def fit(self, X):
        # Khởi tạo ngẫu nhiên centroids
        self.centroids = X[np.random.choice(X.shape[0], self.K, replace=False)]

        for _ in range(self.max_iters):
            # 1. Gán cụm
            clusters = [[] for _ in range(self.K)]
            for idx, x in enumerate(X):
                closest_idx = np.argmin([np.sqrt(np.sum((x - c)**2)) for c in self.centroids])
                clusters[closest_idx].append(idx)
            
            # 2. Cập nhật centroids
            old_centroids = self.centroids.copy()
            for i, cluster in enumerate(clusters):
                if cluster:
                    self.centroids[i] = np.mean(X[cluster], axis=0)
            
            # Kiểm tra hội tụ
            if np.all(old_centroids == self.centroids):
                break
        return clusters