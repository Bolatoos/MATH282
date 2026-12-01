"""Shared evaluation and resource estimates for KRR, Nyström KRR, and RFF."""

import json
import os
import threading
import time

import numpy as np
import psutil
from sklearn.model_selection import KFold


def get_rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def get_memory_usage(func, *args, sample_interval=0.005, **kwargs):
    """Return (function output, elapsed seconds and sampled process RSS)."""
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    peak = baseline
    stop = threading.Event()

    def sample():
        nonlocal peak
        while not stop.wait(sample_interval):
            peak = max(peak, process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    start = time.perf_counter()

    try:
        output = func(*args, **kwargs)
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        monitor.join()
        peak = max(peak, process.memory_info().rss)

    mib = 1024 ** 2
    return output, {
        "time_seconds": float(elapsed),
        "baseline_rss_mib": float(baseline / mib),
        "peak_rss_mib": float(peak / mib),
        "additional_peak_rss_mib": float((peak - baseline) / mib),
    }


def _rbf_flops(n_rows, n_landmarks, n_features, landmark_norm_repeats=1):
    """
    Count arithmetic FLOPs for the supplied rbf_kernel implementation.

    Excludes np.maximum comparisons and np.exp calls.
    Counts each add/subtract/multiply as one FLOP.
    """
    a = n_rows
    b = n_landmarks
    d = n_features
    repeats = landmark_norm_repeats

    # sum(X1**2, axis=1) and sum(X2**2, axis=1)
    x1_norms = a * (2 * d - 1)
    x2_norms = repeats * b * (2 * d - 1)

    # X1 @ X2.T, then:
    # distances *= -2
    # distances += x1_sq
    # distances += x2_sq
    # distances *= -gamma
    pairwise = a * b * (2 * d + 3)

    return x1_norms + x2_norms + pairwise


def get_flops(
    model_name,
    n_train,
    n_test,
    n_features,
    n_components=None,
    batch_size=4096,
):
    """Estimate arithmetic operations for the supplied model implementations.

    An inner product of length d is counted as 2d-1 FLOPs. The LU solve
    uses its leading cost of 2m^3/3 plus approximately 2m^2 for one
    right-hand side.

    These are estimates, not hardware measurements. Transcendental
    functions, random-number generation, memory movement, and comparisons
    are excluded. For Nyström, eigh is also excluded and the retained
    basis is assumed to have full rank m.
    """
    n, t, d = n_train, n_test, n_features
    mib = 1024 ** 2

    if model_name == "ExactKRR":
        fit = (
            _rbf_flops(n, n, d)
            + (2 / 3) * n**3
            + 2 * n**2
        )
        predict = (
            _rbf_flops(t, n, d)
            + t * (2 * n - 1)
        )

        return {
            "estimated_training_flops": float(fit),
            "estimated_inference_flops": float(predict),
            "training_rbf_exp_calls": n * n,
            "inference_rbf_exp_calls": t * n,
            "one_training_kernel_matrix_mib": 8 * n * n / mib,
            "training_kernel_and_A_copy_mib": 16 * n * n / mib,
            "one_test_kernel_matrix_mib": 8 * t * n / mib,
            "note": (
                "RBF exp and memory copies excluded; "
                "LU leading-term estimate"
            ),
        }

    if n_components is None or n_components < 1:
        raise ValueError(
            "n_components is required for NystromKRR and RFF"
        )

    if model_name == "RFF":
        m = n_components

        # X @ W, add phase b, then scale the feature values.
        # cos and random sampling are counted separately.
        train_features = (
            n * m * (2 * d - 1)
            + 2 * n * m
        )

        # Z.T @ Z and Z.T @ y.
        gram = m * m * (2 * n - 1)
        rhs = m * (2 * n - 1)

        # LU solve of the m-by-m ridge system.
        solve = (2 / 3) * m**3 + 2 * m**2

        # The final m accounts for adding lambda to the diagonal.
        fit = train_features + gram + rhs + m + solve

        test_features = (
            t * m * (2 * d - 1)
            + 2 * t * m
        )
        predict = test_features + t * (2 * m - 1)

        return {
            "estimated_training_flops": float(fit),
            "estimated_inference_flops": float(predict),
            "training_cos_calls": n * m,
            "inference_cos_calls": t * m,
            "training_feature_matrix_mib": 8 * n * m / mib,
            "ridge_matrix_mib": 8 * m * m / mib,
            "note": (
                "cos, random sampling, and memory copies excluded; "
                "LU leading-term estimate"
            ),
        }

    if model_name == "NystromKRR":
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        # The model caps the landmark count at n.
        m = min(n_components, n)

        train_batches = (n + batch_size - 1) // batch_size
        test_batches = (t + batch_size - 1) // batch_size

        # The actual retained rank depends on the data.
        # The function only receives dimensions, so assume full rank.
        r = m

        # W = rbf_kernel(landmarks, landmarks, gamma)
        w_kernel = _rbf_flops(m, m, d)

        # Each training batch calls rbf_kernel(X_batch, landmarks, gamma).
        # Landmark squared norms are recomputed in every call.
        c_kernel = _rbf_flops(
            n, m, d, landmark_norm_repeats=train_batches
        )

        # basis = eigenvectors[:, keep] / sqrt(eigenvalues[keep])
        # sqrt calls are excluded; elementwise divisions are counted.
        basis_normalization = m * r

        # tolerance = eps * m * eigenvalues[-1]
        tolerance_ops = 2

        # For each batch:
        # Z_batch = C_batch @ basis, where C is (q,m), basis is (m,r)
        features = n * r * (2 * m - 1)

        # Sum Z_batch.T @ Z_batch across batches.
        # Batch sizes sum to n, and each batch contributes a length-q
        # dot product for every entry of the r-by-r result.
        gram = r * r * (2 * n - train_batches)

        # Sum Z_batch.T @ y_batch across batches.
        rhs = r * (2 * n - train_batches)

        # gram = lambda * eye(r): NumPy's elementwise multiplication
        # covers the full r-by-r array.
        ridge_initialization = r * r

        # gram += batch_gram; rhs += batch_rhs
        accumulation = train_batches * (r * r + r)

        # np.linalg.solve(gram, rhs), estimated as LU plus one RHS solve.
        solve = (2 / 3) * r**3 + 2 * r**2

        # landmark_coef_ = basis @ weights
        final_coef = m * (2 * r - 1)

        fit_without_eigh = (
            w_kernel
            + c_kernel
            + basis_normalization
            + tolerance_ops
            + features
            + gram
            + rhs
            + ridge_initialization
            + accumulation
            + solve
            + final_coef
        )
        
        # Approximate cost of symmetric eigendecomposition with eigenvectors
        eigh_flops = 9.0 * m**3
        fit_with_eigh = fit_without_eigh + eigh_flops
        # Prediction calls rbf_kernel once per test batch, recomputing
        # landmark squared norms each time.
        test_kernel = _rbf_flops(
            t, m, d, landmark_norm_repeats=test_batches
        )
        predict = test_kernel + t * (2 * m - 1)

    return {
        "estimated_training_flops": float(fit_with_eigh),
        "estimated_training_flops_excluding_eigh": float(fit_without_eigh),
        "estimated_inference_flops": float(predict),
        "training_rbf_exp_calls": m * m + n * m,
        "inference_rbf_exp_calls": t * m,
        "landmark_kernel_matrix_mib": 8 * m * m / mib,
        "one_training_batch_kernel_matrix_mib": (
            8 * min(n, batch_size) * m / mib
        ),
        "note": (
            "Training FLOPs include an approximate 9*m^3 cost for eigh; "
            "actual cost depends on the LAPACK implementation. "
            "Numerical rank is assumed to be full."
        ),
    }

    raise ValueError(f"Unknown model_name: {model_name}")


def cross_validation(
    X,
    y,
    model_factory,
    n_folds=5,
    seed=42,
):
    kf = KFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed,
    )

    train_losses = []
    val_losses = []

    for train_idx, val_idx in kf.split(X):
        X_train_fold = X[train_idx]
        X_val_fold = X[val_idx]
        y_train_fold = y[train_idx]
        y_val_fold = y[val_idx]

        model = model_factory()
        model.fit(X_train_fold, y_train_fold)

        train_losses.append(
            get_rmse(
                y_train_fold,
                model.predict(X_train_fold),
            )
        )
        val_losses.append(
            get_rmse(
                y_val_fold,
                model.predict(X_val_fold),
            )
        )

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
    *,
    dataset,
    model_name,
    model_factory,
    gamma,
    lambda_term,
    results_dir,
    n_components=None,
    n_folds=5,
    seed=42,
):
    """Run CV, final fit, train/test evaluation, and save a JSON result."""
    cv_results = cross_validation(
        X_train,
        y_train,
        model_factory,
        n_folds,
        seed,
    )

    model = model_factory()

    _, training_resources = get_memory_usage(
        model.fit,
        X_train,
        y_train,
    )

    train_loss = get_rmse(
        y_train,
        model.predict(X_train),
    )

    y_test_pred, inference_resources = get_memory_usage(
        model.predict,
        X_test,
    )
    test_loss = get_rmse(y_test, y_test_pred)

    result = {
        "dataset": dataset,
        "model": model_name,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": X_train.shape[1],
        "gamma": gamma,
        "lambda": lambda_term,
        "n_folds": n_folds,
        "seed": seed,
        "cross_validation": cv_results,
        "final_train_loss": train_loss,
        "final_test_loss": test_loss,
        #"final_test_predictions": y_test_pred.tolist(),
        "training_time": training_resources["time_seconds"],
        "inference_time": inference_resources["time_seconds"],
        "training_resources": training_resources,
        "inference_resources": inference_resources,
        "cost_estimate": get_flops(
            model_name,
            len(X_train),
            len(X_test),
            X_train.shape[1],
            n_components=n_components,
            batch_size=getattr(model, "batch_size", 4096),
        ),
    }

    if n_components is not None:
        result["n_components"] = n_components
        suffix = (
            f"*m{n_components}"
            if model_name == "RFF"
            else f"*{n_components}"
        )
    else:
        suffix = ""

    results_dir.mkdir(parents=True, exist_ok=True)
    save_path = (
        results_dir
        / f"{gamma:g}*{lambda_term:g}{suffix}.json"
    )

    with open(save_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    return result