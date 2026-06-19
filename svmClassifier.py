import numpy as np

class LinearSVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.n_iterations = n_iterations

        self.weights = None
        self.bias = None

    def fit(self, X, Y):
        n_samples, n_features = X.shape

        Y = np.ravel(Y)
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iterations):
            # Apply hinge loss
            # L = max(0, 1 - Y*Y')
            for i, x_i in enumerate(X):
                condition = Y[i] * (np.dot(x_i, self.weights) + self.bias) >= 1
                if(condition):
                    # correctly predicted, hence just apply lamba regularisation
                    dw = self.lambda_param * self.weights
                    db = 0

                else:
                    dw = self.lambda_param * self.weights - np.dot(Y[i], x_i)
                    db = -Y[i]

                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

    def predict(self, X):
        return np.sign(np.dot(X, self.weights) + self.bias)

class KernalSVMClassifier:
    def __init__(self, learning_rate=0.01, lambda_param=0.01, n_iterations=1000, kernal="rbf", gamma=0.1, degree=3, coeff=1.0):
        # Model parameters
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.n_iterations = n_iterations

        # Kernal parameters
        self.kernal = kernal
        self.gamma = gamma
        self.degree = degree
        self.coeff = coeff
        
        self.X_train = None
        self.Y_train = None
        self.alpha = None
        self.bias = 0

    def _kernal(self, X1, X2):
        if self.kernal == "rbf":
            # ||X1||^2 + ||X2||^2 - 2*X1*X2.T = || X1 - X2 ||^2
            sq_dist = (np.sum(X1**2, axis=1).reshape(-1, 1) + np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T))
            return np.exp(-self.gamma*sq_dist)
        
        elif self.kernal == "linear":
            return np.dot(X1, X2.T)
        
        elif self.kernal == "poly":
            return (self.gamma * np.dot(X1, X2.T) + self.coeff) ** self.degree
        
        else:
            raise ValueError(f"Undefined Kernal: {self.kernal}. Available are 'linear', 'poly' and 'rbf'")  

    def fit(self, X, Y):
        Y = np.where(Y <= 0, -1, 1)
        self.X_train = X
        self.Y_train = Y

        n_samples, n_features = X.shape

        self.alpha = np.zeros(n_samples)

        K = self._kernal(X, X)

        for _ in range(self.n_iterations):
            # Apply hinge loss
            # L = max(0, 1 - Y*Y')
            
            func = np.dot(K, self.alpha) + self.bias

            condition = (self.Y_train * func) < 1

            regu_grad_a = self.lambda_param * np.dot(K, self.alpha)

            to_change_y = self.Y_train * condition
            da = -np.dot(K, to_change_y) / n_samples
            db = -np.sum(to_change_y) / n_samples

            self.alpha -= self.learning_rate * (regu_grad_a + da)
            self.bias -= self.learning_rate * db


    def predict(self, X):
        K_test  = self._kernal(X, self.X_train)
        predict = np.dot(K_test, self.alpha) + self.bias
        Y_pred = np.sign(predict)
        Y_pred = np.where(Y_pred <= 0, 0, 1)
        return Y_pred
        

# Test
if __name__ == "__main__":
    from sklearn.model_selection import train_test_split
    from sklearn.datasets import make_classification
    from sklearn.metrics import accuracy_score

    X, Y = make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=73)
    Y = np.where(Y == 0, -1, 1)
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=43)

    model = KernalSVMClassifier(learning_rate=0.01, lambda_param=0.01, n_iterations=2000, kernal="poly")
    print("Model is now training...")
    model.fit(X_train, Y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy Score: {accuracy_score(Y_test, predictions) * 100:.2f}%")