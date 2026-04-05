import numpy as np
from collections import Counter
from decision_tree import DecisionTree

class RandomForest:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_trees):
            tree = DecisionTree(max_depth=self.max_depth, 
                                min_samples_split=self.min_samples_split, 
                                n_features=self.n_features)
            # Bootstrapping
            n_samples = X.shape[0]
            idxs = np.random.choice(n_samples, n_samples, replace=True)
            tree.fit(X[idxs], y[idxs])
            self.trees.append(tree)

    def predict(self, X):
        predictions = np.array([tree.predict(X) for tree in self.trees])
        # Đảo ngược ma trận để lấy vote theo từng điểm dữ liệu
        tree_preds = np.swapaxes(predictions, 0, 1)
        return np.array([Counter(preds).most_common(1)[0][0] for preds in tree_preds])