import numpy as np

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None

    def fit(self, X):
        # 1. Chuẩn hóa (trừ đi trung bình)
        self.mean = np.mean(X, axis=0)
        X = X - self.mean

        # 2. Tính ma trận hiệp phương sai
        covariance = np.cov(X.T)

        # 3. Tính eigenvalues, eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(covariance)

        # 4. Sắp xếp eigenvectors theo chiều giảm dần của eigenvalues
        eigenvectors = eigenvectors.T
        idxs = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idxs]
        eigenvectors = eigenvectors[idxs]

        # 5. Lưu n components đầu tiên
        self.components = eigenvectors[0:self.n_components]

    def transform(self, X):
        X = X - self.mean
        return np.dot(X, self.components.T)