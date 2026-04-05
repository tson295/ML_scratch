import numpy as np

class SoftMarginSVM:
    def __init__(self, learning_rate=0.001, C=1.0, n_iters=1000):
        self.lr = learning_rate
        self.C = C
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        y_ = np.where(y <= 0, -1, 1)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                margin = y_[idx] * (np.dot(x_i, self.w) - self.b)
                if margin >= 1:
                    self.w -= self.lr * (self.w / n_samples)
                else:
                    self.w -= self.lr * (self.w / n_samples - self.C * y_[idx] * x_i)
                    self.b -= self.lr * (self.C * y_[idx])

    def predict(self, X):
        return np.sign(np.dot(X, self.w) - self.b)

    def hinge_loss(self, X, y):
        y_ = np.where(y <= 0, -1, 1)
        distances = 1 - y_ * (np.dot(X, self.w) - self.b)
        distances[distances < 0] = 0
        return self.C * np.sum(distances) / X.shape[0] + 0.5 * np.dot(self.w, self.w)