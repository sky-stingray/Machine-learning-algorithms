import pandas as pd
import numpy as np
import os
import warnings

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score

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

def run_titanic_task(file=None):
    print("------ Titanic Database ------")

    if not os.path.exists(file):
        print(f"Error: Could not find file at {file}")
        return
    
    data = pd.read_csv(file, low_memory=False)
    X = data.drop('Survived', axis=1)

    if 'SibSp' in X.columns and 'Parch' in X.columns:
        X["FamilyCount"] = X["SibSp"] + X["Parch"] + 1

    if 'Age' in X.columns:
        bins = [0, 13, 19, 60, float("inf")]
        labels = ["Children", "Teens", "Adults", "Senior Citizens"]

        X["AgeGroup"] = pd.cut(X['Age'], bins=bins, labels=labels)

    X = X.drop([c for c in ["PassengerId", "Name", "Ticket", "Cabin", "Age", "Parch", "SibSp"] if c in X.columns], axis=1)

    Y = data['Survived']
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

    categorical_features = ["Pclass", "Sex", "Embarked", "AgeGroup"]
    numerical_features = ["Fare", "FamilyCount"]

    preprocessor = preprocessing_pipeline(categorical_features, numerical_features)

    models = {
        'Logistical Regression': {
            'model': LogisticRegression(max_iter=1000),
            'params': {"classifier__C" : [0.01, 0.05, 0.09, 0.02, 0.03, 0.1, 1.0, 10.0]}
        },
        'SVM Classifier': {
            'model': SVC(),
            'params': {"classifier__C": [0.01, 1.0, 10.0, 0.1],
                       "classifier__kernel": ['linear', 'rbf', 'poly', 'sigmoid'],
                        }
        },
        'Decision Tree (Bagging)': {
            'model': BaggingClassifier(estimator=DecisionTreeClassifier()),
            'params': {'classifier__n_estimators': [5, 10, 50],
                       'classifier__estimator__max_depth': [None, 5, 10, 20]
                       }
        },
        'Decision Tree (Boosting)': {
            'model': AdaBoostClassifier(estimator=DecisionTreeClassifier()),
            'params': {'classifier__n_estimators':[10, 50, 100],
                       'classifier__learning_rate': [0.01, 0.1, 1.0]}
        },
        'Random Forest': {
            'model': RandomForestClassifier(n_jobs=-1, oob_score=True),
            'params': {'classifier__n_estimators': [10, 50, 100],
                       'classifier__max_depth': [None, 5, 10],
                       'classifier__min_samples_split': [2, 5]}
        }
    }

    for name, config in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("classifier", config["model"])
        ])

        GSCV = GridSearchCV(pipeline, config["params"], cv=5, n_jobs=-1, scoring="accuracy")
        GSCV.fit(X_train, Y_train)

        Y_pred = GSCV.predict(X_test)
        acc = accuracy_score(Y_test, Y_pred)
        print(f"Model: {name}")
        print(f"Best Params: {GSCV.best_params_}")
        print(f"Test Accuracy: {acc * 100:.2f}%\n")

def run_houseprices_task():
    pass

if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    run_titanic_task(file='../Data/Titanic_dataset.csv')
    print("="*50)
    run_houseprices_task()