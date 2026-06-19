import numpy as np
import copy

class Node:
    def __init__(self, left=None, right=None, value=None, threshold=None, feature_i=None):
        self.left = left
        self.right = right
        self.threshold = threshold
        self.feature_i = feature_i

        self.value = value

        self.rss = None
        self.tree_rss = None
        self.leaves = 1

    def is_leaf(self):
        return self.left is None and self.right is None

class DecisionTreeRegression:
    def __init__(self, max_depth=float("inf"), alpha=0, min_observation=2):
        self.root = None
        self.max_depth = max_depth
        self.alpha = alpha
        self.min_observation = min_observation
    
    def _get_best_split(self, X, Y, n_features):
        best_split = None
        min_rss = float("inf")

        for i in range(n_features):
            val = X[:, i]
            possible_thresholds = np.unique(val)
            
            for threshold in possible_thresholds:
                left_mask = val <= threshold 
                Y_left = Y[left_mask]
                Y_right = Y[~left_mask]

                if len(Y_left) == 0 or len(Y_right) == 0:
                    continue

                rss_left = Y_left.var() * len(Y_left) if len(Y_left) > 0 else 0
                rss_right = Y_right.var() * len(Y_right) if len(Y_right) > 0 else 0
                curr_total_rss = rss_left + rss_right

                if curr_total_rss < min_rss:
                    min_rss = curr_total_rss
                    best_split = [i, threshold]

        return best_split

    def _build_tree(self, X, Y, current_depth):
        n_sample, n_features = X.shape

        # If it were a leaf
        node_value = np.mean(Y)
        node_rss = np.sum((Y - node_value) ** 2)

        if(current_depth < self.max_depth and node_rss > 0 and n_sample >= self.min_observation):
            best_split = self._get_best_split(X, Y, n_features)

            if best_split is not None:
                left_mask = X[:, best_split[0]] <= best_split[1]
                left_child = self._build_tree(X[left_mask, :], Y[left_mask], current_depth=current_depth+1)
                right_child = self._build_tree(X[~left_mask, :], Y[~left_mask], current_depth=current_depth+1)

                node = Node(left=left_child, right=right_child, threshold=best_split[1], feature_i=best_split[0], value=node_value)
                node.rss = node_rss
                return node
            
        leaf = Node(value=node_value)
        leaf.rss = node_rss
        return leaf

    def _update_tree(self, node):
        if node.is_leaf():
            node.tree_rss = node.rss
            node.leaves = 1
            return
        
        self._update_tree(node.left)
        self._update_tree(node.right)

        node.tree_rss = node.left.tree_rss + node.right.tree_rss
        node.leaves = node.left.leaves + node.right.leaves
    
    def _weakest_link(self, node):
        if node.is_leaf():
            return float('inf'), None
        
        effective_alpa = (node.rss - node.tree_rss) / (node.leaves - 1)

        min_alpha = effective_alpa
        prune_node = node

        if not node.left.is_leaf():
            left_alpha, left_node = self._weakest_link(node.left)
            if left_alpha < min_alpha:
                min_alpha = left_alpha
                prune_node = left_node

        if not node.right.is_leaf():
            right_alpha, right_node = self._weakest_link(node.right)
            if(right_alpha < min_alpha):
                min_alpha = right_alpha
                prune_node = right_node

        return min_alpha, prune_node
    
    def _prune(self):
        while True:
            self._update_tree(self.root)

            if self.root.is_leaf():
                break

            effective_alpha, prune_node = self._weakest_link(self.root)
            if (effective_alpha <= self.alpha):
                prune_node.left = None
                prune_node.right = None
                prune_node.tree_rss = prune_node.rss
                prune_node.leaves = 1
            else:
                break

    def ccp_optimise(self, X, Y):
        self.root = self._build_tree(X, Y, current_depth=0)
        self._update_tree(self.root)
        alphas = [0]

        while not self.root.is_leaf():
            min_effective_alpha, prune_node = self._weakest_link(self.root)
            alphas.append(min_effective_alpha)
            prune_node.left = None
            prune_node.right = None
            prune_node.tree_rss = prune_node.rss
            prune_node.leaves = 1

        return np.sort(np.unique(alphas))

    def _prune_from_existing(self, prebuilt, alpha):
        self.root = copy.deepcopy(prebuilt)
        self.alpha = alpha
        if alpha > 0:
            self._prune()


    def fit(self, X, Y):
        self.root = self._build_tree(X, Y, current_depth=0)

        if self.alpha > 0:
            self._prune()   

    def _traverse(self, x, node):
        if node.is_leaf():
            return node.value
        
        if x[node.feature_i] <= node.threshold:
            return self._traverse(x, node.left)
        
        return self._traverse(x, node.right)

    def predict(self, X):
        return np.array([self._traverse(x, self.root) for x in X])

class BaggingRegression():
    def __init__(self, B=10):
        self.B = B
        self.trees = []

    def fit(self, X, Y):
        n_samples, n_features = X.shape
        self.trees = []
        for _ in range(self.B):
            i = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, Y_boot = X[i], Y[i]

            tree = DecisionTreeRegression()
            tree.fit(X_boot, Y_boot)
            self.trees.append(tree)

    def predict(self, X):
        preds = np.array([tree.predict(X) for tree in self.trees])
        return np.mean(preds, axis=0)

class GradientBoostingRegression():
    def __init__(self, B=100, lambda_param=0.1, d=1):
        self.B = B
        self.trees = []
        self.d = d
        self.lambda_param = lambda_param

    def fit(self, X, Y):
        self.trees = []
        r = Y.copy()

        for _ in range(self.B):
            tree = DecisionTreeRegression(max_depth=self.d)
            tree.fit(X, r)

            preds = tree.predict(X)
            r = r - (self.lambda_param * preds)

            self.trees.append(tree)    

    def predict(self, X):
        preds = np.array([tree.predict(X) for tree in self.trees])
        return np.sum(self.lambda_param * preds, axis=0)   

if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split, KFold
    from sklearn.metrics import mean_squared_error
    import time

    X, Y = make_regression(n_samples=400, n_features=5, noise=4.0, random_state=23)
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=27)

    start_time = time.perf_counter()

    model = DecisionTreeRegression()
    alphas = model.ccp_optimise(X_train, Y_train)

    print(f"no. of alphas: {len(alphas)}")

    k_folds = 5
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=31)
    alpha_score = {alpha: [] for alpha in alphas}

    for train_i, val_i in kf.split(X_train):
        X_train_k, X_val_k = X_train[train_i], X_train[val_i]
        Y_train_k, Y_val_k = Y_train[train_i], Y_train[val_i]
        full = DecisionTreeRegression()._build_tree(X_train, Y_train, current_depth=0)
        for alpha in alphas:
            tree = DecisionTreeRegression()
            tree._prune_from_existing(full, alpha)
            tree.fit(X_train_k, Y_train_k)
            preds = tree.predict(X_val_k)
            alpha_score[alpha].append(mean_squared_error(Y_val_k, preds))

    mean_score = [np.mean(alpha_score[a]) for a in alphas]
    best_alphas = alphas[np.argmin(mean_score)]
    print(f"Best estimated alpha for CCP: {best_alphas}")
    end_time = time.perf_counter()

    print(f"Time required: {end_time - start_time:.4f} seconds.\n")

    model = DecisionTreeRegression(alpha=best_alphas)
    model.fit(X_train, Y_train)
    preds = model.predict(X_test)
    mse_preds = mean_squared_error(Y_test, preds)

    print(f"MSE using CCP: {mse_preds:.2f}\n")

    bag_reg = BaggingRegression(B=300)
    bag_reg.fit(X_train, Y_train)
    preds = bag_reg.predict(X_test)
    print(f"MSE using Bagging: {mean_squared_error(Y_test, preds):.2f}\n")

    gb_reg = GradientBoostingRegression(B=100, lambda_param=0.1, d=2)
    gb_reg.fit(X_train, Y_train)
    preds = gb_reg.predict(X_test)
    print(f"MSE using Boosting: {mean_squared_error(Y_test, preds):.2f}\n")