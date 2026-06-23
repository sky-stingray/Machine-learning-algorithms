import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier

def preprocessing_pipeline(categorical_features, numerical_features):
    categorical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy="constant", fill_value="missing")),
        ('onehot', OneHotEncoder(handle_unknown="ignore"))
    ])

    numerical_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, categorical_features),
            ("num", numerical_pipeline, numerical_features)
        ])
    
    return preprocessor

data = pd.read_csv('../Data/Titanic_dataset.csv')

X = data.drop('Survived', axis=1)
if 'Age' in X.columns:
        bins = [0, 13, 19, 60   , float("inf")]
        labels = ["Children", "Teens", "Adults", "Senior Citizens"]

        X["AgeGroup"] = pd.cut(X['Age'], bins=bins, labels=labels)

X = X.drop([c for c in ["PassengerId", "Name", "Ticket", "Cabin", "Age"] if c in X.columns], axis=1)

print(X.head())
Y = data['Survived']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

categorical_features = ["Pclass", "Sex", "Embarked"]
numerical_features = ["Fare", "Parch", "SibSp"]

preprocessor = preprocessing_pipeline(categorical_features, numerical_features)

pipline = Pipeline(steps=[
    ("Preprocessing", preprocessor),
    ("classifier", RandomForestClassifier())
])

pipline.fit(X_train, Y_train)

forest = pipline.named_steps["classifier"]
importance = forest.feature_importances_
std = np.std([tree.feature_importances_ for tree in forest.estimators_], axis=0)

feature_name = X.columns.to_list()

result = permutation_importance(
    pipline, X_test, Y_test, n_repeats=10, n_jobs=2
)
forest_importances = pd.Series(result.importances_mean, index=feature_name)

Y_preds = pipline.predict(X_test)
print(f"Accuracy: {accuracy_score(Y_preds, Y_test)*100 :.2f}%")

fig, ax = plt.subplots()
forest_importances.plot.bar(yerr=result.importances_std, ax=ax)
ax.set_title("Feature importances using MDI")
ax.set_ylabel("Mean decrease in Impurity")
fig.tight_layout()

plt.show()