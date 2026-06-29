import numpy as np

class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weight = None
        self.bias = None

    def _sigmoid(self, z):
        z = np.clip(z, -250, 250)
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, Y):
        n_samples, n_features = X.shape
        self.weight = np.zeros(n_features)
        self.bias = 0

        for i in range(self.n_iterations):
            z = np.dot(X, self.weight) + self.bias

            Y_pred = self._sigmoid(z)

            dw = (1 / n_samples) * np.dot(X.T, (Y_pred - Y))
            db = (1 / n_samples) * np.sum(Y_pred - Y)

            self.weight -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_with_probs(self, X):
        Z = np.dot(X, self.weight) + self.bias
        prob = self._sigmoid(Z)

        return np.vstack((1 - prob, prob)).T

    def predict(self, X, threshold=0.5):
        probs = self.predict_with_probs(X)[:, 1]

        Y_pred = [1 if prob > threshold else 0 for prob in probs]
        return np.array(Y_pred)

# Test
if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn.datasets import make_classification
    from sklearn.metrics import accuracy_score

    X, Y = make_classification(n_samples=1000, n_features=2, n_redundant=0, n_clusters_per_class=1, n_classes=2, random_state=73)
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=43)

    model = LogisticRegression(learning_rate=0.1, n_iterations=1000)
    print("Model is now training...")
    model.fit(X_train, Y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy Score: {accuracy_score(Y_test, predictions) * 100:.2f}%")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(9,6))
    plt.scatter(X_test[:, 0], X_test[:, 1], c=Y_test, cmap='bwr', edgecolors="k", label="Data points")

    x1_min, x1_max = X_test[:, 0].min() - 1, X_test[:, 0].max() + 1
    x1_val = np.linspace(x1_min, x1_max, 200)
    x2_val = -(model.weight[0] * x1_val + model.bias) / model.weight[1]

    plt.plot(x1_val, x2_val, color="black", linestyle="--", label="Regression line", linewidth="2")
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.legend()
    plt.grid(True)
    plt.savefig("Logistical_regression_plot.png")
    plt.show()