import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

class SimpleLinearRegression:
    def __init__(self):
        self.coefficients = None
        self.R2Score = None

    def fit(self, X, Y):
        n = len(X)
        X_b = np.c_[np.ones((n, 1)), X]
        self.coefficients = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(Y)

    def predict(self, X):
        n = len(X)
        X_b = np.c_[np.ones((n, 1)), X]
        return X_b.dot(self.coefficients)
    
    def score(self, X, Y):
        Y_pred = self.predict(X)

        SSR = np.sum((Y - Y_pred) ** 2)
        SST = np.sum((Y - np.mean(Y)) ** 2)

        self.R2Score = 1 - (SSR / SST)

        n = len(X)
        p = len(self.coefficients)
        df_model = p
        df_error = n - p - 1

        mean_square_model = (SST - SSR) / df_model
        mean_square_error = SSR / df_error

        F_stat = (mean_square_model / mean_square_error)

        p_value = stats.f.sf(F_stat, df_model, df_error)

        return self.R2Score, F_stat, p_value

if __name__ == "__main__":
    print("Running")
    np.random.seed(40)
    X = np.random.rand(50, 1) * 100
    Y = 3.5 * X + np.random.randn(50, 1) * 20

    X_test = np.random.rand(25, 1) * 100
    Y_test = 3.5 * X_test + np.random.randn(25, 1) * 20

    model = SimpleLinearRegression()
    model.fit(X, Y)

    Y_pred = model.predict(X)
    r2, f_stat, p_val = model.score(X_test, Y_test)

    print(f"R2: {r2:.4f}")
    print(f"F:  {f_stat:.4f}")
    print(f"P:  {p_val:.4f}")

    plt.figure(figsize=(8,6))
    plt.scatter(X, Y, color="blue", label="Data points")
    plt.plot(X, Y_pred, color="red", label="Regression line", linewidth="2")
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)
    plt.savefig("Linear_regression_plot.png")
    plt.show()