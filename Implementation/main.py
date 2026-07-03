import pandas as pd
import numpy as np
import os
import warnings

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier, RandomForestRegressor, BaggingRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, cross_val_predict
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, recall_score, f1_score, confusion_matrix, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing

import optuna

def evaluate_classification(Y_true, Y_pred, model_name):
    print(f"Accuracy: {accuracy_score(Y_true, Y_pred)*100:.2f}%")
    print(f"Recall: {recall_score(Y_true, Y_pred):.4f}")
    print(f"F1_Score: {f1_score(Y_true, Y_pred):.4f}")

    # cm = confusion_matrix(Y_true, Y_pred)
    # plt.figure(figsize=(5, 4))
    # sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    # plt.title(f"Confusion Matrix ({model_name})")
    # plt.ylabel("Actual True Label")
    # plt.xlabel("Model Prediction")
    # plt.show()


def evaluate_regresion(Y_true, Y_preds):
    print(f"Mean Absolute Error (MAE): {mean_absolute_error(Y_true, Y_preds):.2f}")
    print(f"Mean Squared Error (MSE): {mean_squared_error(Y_true, Y_preds):.2f}")
    print(f"Root Mean Squared Error (RSME): {np.sqrt(mean_squared_error(Y_true, Y_preds)):.2f}")
    print(f"R-Squared (R2): {r2_score(Y_true, Y_preds):.2f}")

    # WAPE, MAPE, SMAPE, (because the above are not scale free)
    print(f"Weighted Absolute Percentage Error (WAPE): {np.sum(np.abs(Y_true - Y_preds)) / np.sum(np.abs(Y_true)):.2f}")
    print(f"Symmetric Mean Absolute Percetage Error (SMAPE): {np.mean((np.abs(Y_true - Y_preds)) / (np.abs(Y_true) + np.abs(Y_preds))) * 100:.2f}")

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
            'model': SVC(probability=True),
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

    best_models = {}

    for name, config in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("classifier", config["model"])
        ])

        GSCV = GridSearchCV(pipeline, config["params"], cv=5, n_jobs=-1, scoring="accuracy")
        GSCV.fit(X_train, Y_train)

        best_models[name] = GSCV.best_estimator_

        Y_pred = GSCV.predict(X_test)
        print(f"Model: {name}")
        print(f"Best Params: {GSCV.best_params_}")
        evaluate_classification(Y_test, Y_pred, name)
        print("")

    return {
        'models': best_models,
        'X_train': X_train,
        'X_test': X_test,
        'Y_train': Y_train,
        'Y_test': Y_test,
        'categorical_features': categorical_features,
        'numerical_features': numerical_features,
    }

def run_houseprices_task():
    print("------ Starting House Prices Dataset ------")

    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    Y = housing.target

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)
    numeric_features = X.columns.to_list()

    preprocessor = preprocessing_pipeline(numerical_features=numeric_features, categorical_features=[])

    polynomialRegression = Pipeline(steps=[
        ("poly_features", PolynomialFeatures(degree=3, include_bias=False)),
        ("linear_regression", LinearRegression())
    ])

    def objective(trial):
        n_estimators = trial.suggest_int('n_estimator', 50, 300)
        max_depth = trial.suggest_int('max_depth', 5, 30)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)

        randomforest = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,  
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1
        )

        pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("regressor", randomforest)
        ])

        scores = cross_val_score(
            pipeline, X_train, Y_train,
            cv=3,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1
        )

        rmse = -1 * scores.mean()
        return rmse
    
    models = {
        'Linear Regression': {
            'model': polynomialRegression,
            'params': {}
        },
        'SVR Regressor': {
            'model': SVR(),
            'params':{
                'regressor__kernel': ['linear'],
                'regressor__epsilon': [0.05, 0.1, 0.2, 0.3],
                'regressor__C': [0.2, 0.5, 0.8, 1]
                }
        },
        'Decision Tree (Bagging)': {
            'model': BaggingRegressor(estimator=DecisionTreeRegressor()),
            'params': {
                'regressor__n_estimators': [10, 50],
                'regressor__estimator__max_depth': [None, 10, 20]
            }
        },
        'Decision Tree (Boosting)': {
            'model': GradientBoostingRegressor(),
            'params': {
                'regressor__n_estimators': [10, 50, 100],
                'regressor__max_depth': [3, 10, None],
                'regressor__learning_rate': [0.01, 0.1, 1.0, 10.0]
            }
        }
    }

    best_models = {}

    for name, config in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessing", preprocessor),
            ("regressor", config["model"])
        ])

        GSCV = GridSearchCV(pipeline, config["params"], cv=5, n_jobs=-1, scoring="neg_root_mean_squared_error")
        GSCV.fit(X_train, Y_train)

        best_models[name] = GSCV.best_estimator_

        Y_pred = GSCV.predict(X_test)
        print(f"Model: {name}")
        print(f"Best Params: {GSCV.best_params_}")
        evaluate_regresion(Y_test, Y_pred)
        print("")

    study = optuna.create_study(direction="minimize", study_name="Random Forest Housing Prices")

    study.optimize(objective, n_trials=30)

    print(f"Best RMSE Achieved: {study.best_value:.4f}")
    for key, value in study.best_params.items():
        print(f"{key}: {value}")

    best_rf = RandomForestRegressor(
        n_estimators=study.best_params['n_estimator'],
        max_depth=study.best_params['max_depth'],
        min_samples_split=study.best_params['min_samples_split'],
        min_samples_leaf=study.best_params['min_samples_leaf'],
        n_jobs=-1
    )
    rf_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("regressor", best_rf)
    ])
    rf_pipeline.fit(X_train, Y_train)
    best_models['Random Forest (Optuna)'] = rf_pipeline

    Y_pred_rf = rf_pipeline.predict(X_test)
    print(f"\nModel: Random Forest (Optuna)")
    evaluate_regresion(Y_test, Y_pred_rf)

    return {
        'models': best_models,
        'X_train': X_train,
        'X_test': X_test,
        'Y_train': Y_train,
        'Y_test': Y_test,
        'numerical_features': numeric_features,
    }


if __name__ == "__main__":
    warnings.filterwarnings('ignore')

    titanic_results = run_titanic_task(file='../Data/Titanic_dataset.csv')
    if titanic_results:
        from bayesian_stacking import run_bhs_classification
        run_bhs_classification(titanic_results)

    print("=" * 50)

    housing_results = run_houseprices_task()
    if housing_results:
        from bayesian_stacking import run_bhs_regression
        run_bhs_regression(housing_results)