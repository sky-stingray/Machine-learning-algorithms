# Use all the different models in main.py

from linearRegression import SimpleLinearRegression
from decisionTree import DecisionTreeRegression, DecisionTreeClassifier, BaggingRegression, AdaptiveBoosting, GradientBoostingRegression
from logisticRegression import LogisticRegression
from svmClassifier import KernalSVMClassifier

from sklearn.datasets import make_classification, make_regression, make_friedman1
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor

print("------ Regression Models ------\n")

# X, Y = make_regression(n_samples=1000, n_features=5, noise=40)
X, Y = make_friedman1(n_samples=1000, n_features=5, noise=1)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

simLinReg = SimpleLinearRegression()
simLinReg.fit(X_train, Y_train)

preds = simLinReg.predict(X_test)
print(f"MSE of simple Linear Regression: {mean_squared_error(preds, Y_test):.3f}\n")

decTreeReg = DecisionTreeRegression(max_depth=10)
decTreeReg.fit(X_train, Y_train)

preds = decTreeReg.predict(X_test)
print(f"MSE of Base Decision Tree Regressor: {mean_squared_error(preds, Y_test):.3f}\n")

bagReg = BaggingRegression(B=50)
bagReg.fit(X_train, Y_train)

preds = bagReg.predict(X_test)
print(f"MSE of Bootstrap Agregating of DTrees: {mean_squared_error(preds, Y_test):.3f}\n")

boostReg = GradientBoostingRegression(B=100)
boostReg.fit(X_train, Y_train)

preds = boostReg.predict(X_test)
print(f"MSE of Boosting of DTrees: {mean_squared_error(preds, Y_test):.3f}\n")



print("------ Classification Models ------\n")

X, Y = make_classification(n_samples=1000, n_features=5, n_classes=2)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

logReg = LogisticRegression()
logReg.fit(X_train, Y_train)

preds = logReg.predict(X_test)
print(f"Accuracy score of Logistic Regression: {accuracy_score(preds, Y_test) * 100 :.2f}%\n")

svmClas = KernalSVMClassifier(kernal="poly", degree=4)
svmClas.fit(X_train, Y_train)

preds = svmClas.predict(X_test)
print(f"Accuracy score of SVM classifier (Polynomial kernal): {accuracy_score(preds, Y_test) * 100 :.2f}%\n")

decTreeClass = DecisionTreeClassifier(max_depth=5)
decTreeClass.fit(X_train, Y_train)

preds = decTreeClass.predict(X_test)
print(f"Accuracy score of Base Decision Tree: {accuracy_score(preds, Y_test) * 100 :.2f}%\n")

adaBoost = AdaptiveBoosting(B=50)
adaBoost.fit(X_train, Y_train)

preds = adaBoost.predict(X_test)
print(f"Accuracy score of Adaptive Boosted Decision Tree: {accuracy_score(preds, Y_test) * 100 :.2f}%\n")