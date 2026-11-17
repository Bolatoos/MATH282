import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

import loader
from models.RFF import RFF


# Configuration
DATASET = "Wine Quality_Q1"
GAMMA_LIST = [0.01]
LAMBDA_LIST = [0.01]

# Number of random Fourier features
N_COMPONENTS_LIST = [10, 50, 100, 200, 500, 1000, 2000, 3000, 4000, 5000]

N_FOLDS = 5
SEED = 42
RESULTS_DIR = Path("RFF_Results") / DATASET


def rmse(y_true, y_pred):
    """Compute root mean squared error."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def cross_validation(X, y, gamma, lambda_term, n_components):
    """Run K-fold cross-validation for one hyperparameter setting."""
    kf = KFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    train_losses = []
    val_losses = []

    for train_idx, val_idx in kf.split(X):
        X_train_fold = X[train_idx]
        X_val_fold = X[val_idx]
        y_train_fold = y[train_idx]
        y_val_fold = y[val_idx]

        model = RFF(
            gamma=gamma,
            lambda_term=lambda_term,
            n_components=n_components,
            random_state=SEED,
        )

        # Train on the current fold
        model.fit(X_train_fold, y_train_fold)

        # Training RMSE
        y_train_pred = model.predict(X_train_fold)
        train_losses.append(rmse(y_train_fold, y_train_pred))

        # Validation RMSE
        y_val_pred = model.predict(X_val_fold)
        val_losses.append(rmse(y_val_fold, y_val_pred))

    return {
        "mean_cv_train_loss": float(np.mean(train_losses)),
        "std_cv_train_loss": float(np.std(train_losses)),
        "mean_cv_val_loss": float(np.mean(val_losses)),
        "std_cv_val_loss": float(np.std(val_losses)),
        "fold_train_losses": train_losses,
        "fold_val_losses": val_losses,
    }


def run_experiment(
    X_train,
    X_test,
    y_train,
    y_test,
    gamma,
    lambda_term,
    n_components
):
    # Cross-validation
    cv_results = cross_validation(
        X_train,
        y_train,
        gamma=gamma,
        lambda_term=lambda_term,
        n_components=n_components
    )

    # Fit the final model on the full training set
    model = RFF(
        gamma=gamma,
        lambda_term=lambda_term,
        n_components=n_components,
        random_state=SEED,
    )

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    # Final training loss
    y_train_pred = model.predict(X_train)
    train_loss = rmse(y_train, y_train_pred)

    # Final test loss and inference time
    start = time.perf_counter()
    y_test_pred = model.predict(X_test)
    inference_time = time.perf_counter() - start

    test_loss = rmse(y_test, y_test_pred)

    result = {
        "dataset": DATASET,
        "model": "RFF",

        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": X_train.shape[1],
        "n_components": n_components,

        "gamma": gamma,
        "lambda": lambda_term,

        "n_folds": N_FOLDS,
        "seed": SEED,

        "cross_validation": cv_results,

        "final_train_loss": train_loss,
        "final_test_loss": test_loss,

        "training_time": training_time,
        "inference_time": inference_time,
    }

    # Include n_components in the filename so different RFF sizes
    # do not overwrite one another.
    filename = (
        f"{gamma:g}*{lambda_term:g}*m{n_components}.json"
    )
    save_path = RESULTS_DIR / filename

    with open(save_path, "w") as f:
        json.dump(result, f, indent=4)

    return result


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load the dataset once
    X_train, X_test, y_train, y_test = loader.load_wine_quality(
        random_state=SEED
    )

    all_results = []

    print(
        "\nGamma | Lambda | Components | "
        "CV Train RMSE | CV Val RMSE | Test RMSE"
    )
    print("-" * 90)

    # Grid search
    for gamma in GAMMA_LIST:
        for lambda_term in LAMBDA_LIST:
            for n_components in N_COMPONENTS_LIST:
                result = run_experiment(
                    X_train=X_train,
                    X_test=X_test,
                    y_train=y_train,
                    y_test=y_test,
                    gamma=gamma,
                    lambda_term=lambda_term,
                    n_components=n_components
                )

                all_results.append(result)
                cv = result["cross_validation"]

                print(
                    f"{gamma:<8g} | "
                    f"{lambda_term:<8g} | "
                    f"{n_components:<10d} | "
                    f"{cv['mean_cv_train_loss']:<13.6f} | "
                    f"{cv['mean_cv_val_loss']:<11.6f} | "
                    f"{result['final_test_loss']:.6f}"
                )

    # Select the best hyperparameters by CV validation RMSE
    best = min(
        all_results,
        key=lambda r: r["cross_validation"]["mean_cv_val_loss"],
    )

    print("\n========================================")
    print("Best RFF Hyperparameters")
    print("========================================")
    print(f"Gamma: {best['gamma']}")
    print(f"Lambda: {best['lambda']}")
    print(f"Number of components: {best['n_components']}")
    print(
        f"CV Train RMSE: "
        f"{best['cross_validation']['mean_cv_train_loss']:.6f}"
    )
    print(
        f"CV Validation RMSE: "
        f"{best['cross_validation']['mean_cv_val_loss']:.6f}"
    )
    print(f"Final Train RMSE: {best['final_train_loss']:.6f}")
    print(f"Final Test RMSE: {best['final_test_loss']:.6f}")
    print("\nAll experiments completed!")


if __name__ == "__main__":
    main()