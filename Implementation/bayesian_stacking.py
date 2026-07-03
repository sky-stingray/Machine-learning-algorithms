import numpy as np
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def generate_oof_predictions(models, X_train, Y_train, task, cv=5):
    oof = {}
    for name, pipeline in models.items():
        print(f"  OOF predictions for {name}...")
        unfitted = clone(pipeline)
        if task == "classification":
            oof[name] = cross_val_predict(
                unfitted, X_train, Y_train, cv=cv, method="predict_proba"
            )[:, 1]
        else:
            oof[name] = cross_val_predict(unfitted, X_train, Y_train, cv=cv)
    return oof


def build_bhs_classification(oof_matrix, X_covariates, Y_train, model_names):
    K = len(model_names)
    D = X_covariates.shape[1]

    with pm.Model() as bhs:
        mu_beta = pm.Normal("mu_beta", mu=0, sigma=1, shape=(D,))
        sigma_beta = pm.HalfNormal("sigma_beta", sigma=1)
        beta = pm.Normal("beta", mu=mu_beta, sigma=sigma_beta, shape=(K, D))

        mu_alpha = pm.Normal("mu_alpha", mu=0, sigma=1)
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=1)
        alpha = pm.Normal("alpha", mu=mu_alpha, sigma=sigma_alpha, shape=(K,))

        logits = alpha + pt.dot(X_covariates, beta.T)
        weights = pm.math.softmax(logits, axis=1)

        p_mix = pt.sum(weights * oof_matrix, axis=1)
        p_mix = pt.clip(p_mix, 1e-6, 1 - 1e-6)

        pm.Bernoulli("y_obs", p=p_mix, observed=Y_train)

        trace = pm.sample(
            2000, tune=1000, cores=4, target_accept=0.9, random_seed=42
        )

    return bhs, trace


def build_bhs_regression(oof_matrix, X_covariates, Y_train, model_names):
    K = len(model_names)
    D = X_covariates.shape[1]

    with pm.Model() as bhs:
        mu_beta = pm.Normal("mu_beta", mu=0, sigma=1, shape=(D,))
        sigma_beta = pm.HalfNormal("sigma_beta", sigma=1)
        beta = pm.Normal("beta", mu=mu_beta, sigma=sigma_beta, shape=(K, D))

        mu_alpha = pm.Normal("mu_alpha", mu=0, sigma=1)
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=1)
        alpha = pm.Normal("alpha", mu=mu_alpha, sigma=sigma_alpha, shape=(K,))

        logits = alpha + pt.dot(X_covariates, beta.T)
        weights = pm.math.softmax(logits, axis=1)

        mu_pred = pt.sum(weights * oof_matrix, axis=1)
        sigma_y = pm.HalfNormal("sigma_y", sigma=1)

        pm.Normal("y_obs", mu=mu_pred, sigma=sigma_y, observed=Y_train)

        trace = pm.sample(
            2000, tune=1000, cores=4, target_accept=0.9, random_seed=42
        )

    return bhs, trace


def predict_bhs(trace, models, X_test, X_test_covariates, task):
    model_names = list(models.keys())
    K = len(model_names)

    if task == "classification":
        test_preds = np.column_stack(
            [models[name].predict_proba(X_test)[:, 1] for name in model_names]
        )
    else:
        test_preds = np.column_stack(
            [models[name].predict(X_test) for name in model_names]
        )

    post = trace.posterior
    alpha_samples = post["alpha"].values.reshape(-1, K)
    beta_samples = post["beta"].values.reshape(-1, K, X_test_covariates.shape[1])

    n_samples = alpha_samples.shape[0]
    preds = np.zeros((n_samples, X_test.shape[0]))
    weights_all = np.zeros((n_samples, X_test.shape[0], K))

    for s in range(n_samples):
        logits = alpha_samples[s] + X_test_covariates @ beta_samples[s].T
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        w = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        weights_all[s] = w
        preds[s] = (w * test_preds).sum(axis=1)

    return preds, weights_all, test_preds


def plot_weights(weights_all, model_names, covariate_values, covariate_name):
    mean_weights = weights_all.mean(axis=0)  # (N, K)
    avg_w = mean_weights.mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(model_names, avg_w, color="steelblue")
    axes[0].set_ylabel("Average Weight")
    axes[0].set_title("BHS Average Model Weights")
    axes[0].tick_params(axis="x", rotation=45)

    sort_idx = np.argsort(covariate_values)
    for k, name in enumerate(model_names):
        axes[1].scatter(
            covariate_values[sort_idx],
            mean_weights[sort_idx, k],
            alpha=0.3,
            s=5,
            label=name,
        )
    axes[1].set_xlabel(covariate_name)
    axes[1].set_ylabel("Weight")
    axes[1].set_title(f"Model Weights vs {covariate_name}")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.show()


def run_bhs_classification(results):
    models = results["models"]
    X_train = results["X_train"]
    X_test = results["X_test"]
    Y_train = results["Y_train"]
    Y_test = results["Y_test"]
    model_names = list(models.keys())

    print("\n" + "=" * 50)
    print("Bayesian Hierarchical Stacking (Classification)")
    print("=" * 50)

    print("Generating out-of-fold predictions...")
    oof = generate_oof_predictions(models, X_train, Y_train, task="classification")
    oof_matrix = np.column_stack([oof[name] for name in model_names])

    covariate_cols = ["Pclass", "Fare", "FamilyCount"]
    scaler = StandardScaler()
    X_cov_train = scaler.fit_transform(X_train[covariate_cols].fillna(0).values)
    X_cov_test = scaler.transform(X_test[covariate_cols].fillna(0).values)

    print("Fitting BHS model (this may take a few minutes)...")
    bhs_model, trace = build_bhs_classification(
        oof_matrix, X_cov_train, Y_train.values, model_names
    )

    print("\nPosterior Summary:")
    print(
        az.summary(
            trace, var_names=["alpha", "mu_alpha", "sigma_alpha", "sigma_beta"]
        )
    )

    preds, weights_all, test_preds = predict_bhs(
        trace, models, X_test, X_cov_test, task="classification"
    )
    p_bhs = preds.mean(axis=0)
    y_pred_bhs = (p_bhs > 0.5).astype(int)

    print(f"\nBHS Ensemble Accuracy: {accuracy_score(Y_test, y_pred_bhs) * 100:.2f}%")

    print("\nIndividual Model Comparison:")
    for name, pipeline in models.items():
        y_pred_ind = pipeline.predict(X_test)
        print(f"  {name}: {accuracy_score(Y_test, y_pred_ind) * 100:.2f}%")

    plot_weights(
        weights_all, model_names, X_test["Fare"].fillna(0).values, "Fare"
    )

    return trace, p_bhs


def run_bhs_regression(results):
    models = results["models"]
    X_train = results["X_train"]
    X_test = results["X_test"]
    Y_train = results["Y_train"]
    Y_test = results["Y_test"]
    model_names = list(models.keys())

    print("\n" + "=" * 50)
    print("Bayesian Hierarchical Stacking (Regression)")
    print("=" * 50)

    print("Generating out-of-fold predictions...")
    oof = generate_oof_predictions(models, X_train, Y_train, task="regression")
    oof_matrix = np.column_stack([oof[name] for name in model_names])

    covariate_cols = ["MedInc", "Latitude", "Longitude"]
    scaler = StandardScaler()
    X_cov_train = scaler.fit_transform(X_train[covariate_cols].values)
    X_cov_test = scaler.transform(X_test[covariate_cols].values)

    print("Fitting BHS model (this may take a few minutes)...")
    bhs_model, trace = build_bhs_regression(
        oof_matrix, X_cov_train, Y_train.values, model_names
    )

    print("\nPosterior Summary:")
    print(
        az.summary(
            trace,
            var_names=["alpha", "mu_alpha", "sigma_alpha", "sigma_beta", "sigma_y"],
        )
    )

    preds, weights_all, test_preds = predict_bhs(
        trace, models, X_test, X_cov_test, task="regression"
    )
    y_pred_bhs = preds.mean(axis=0)

    rmse = np.sqrt(mean_squared_error(Y_test, y_pred_bhs))
    r2 = r2_score(Y_test, y_pred_bhs)
    print(f"\nBHS Ensemble RMSE: {rmse:.4f}")
    print(f"BHS Ensemble R²:   {r2:.4f}")

    print("\nIndividual Model Comparison:")
    for name, pipeline in models.items():
        y_pred_ind = pipeline.predict(X_test)
        ind_rmse = np.sqrt(mean_squared_error(Y_test, y_pred_ind))
        print(f"  {name}: RMSE={ind_rmse:.4f}, R²={r2_score(Y_test, y_pred_ind):.4f}")

    plot_weights(weights_all, model_names, X_test["MedInc"].values, "MedInc")

    return trace, y_pred_bhs
