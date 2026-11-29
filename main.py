import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from sklearn.model_selection import KFold

import loader
from models.KRR import ExactKRR


# ============================================================
# Configuration
# ============================================================

DATASET = "California Housing_best"
GAMMA_LIST = [0.01]
LAMBDA_LIST = [0.1]
N_FOLDS = 5
SEED = 42
RESULTS_DIR = Path("KRR_Results") / DATASET


# ============================================================
# Evaluation
# ============================================================

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ============================================================
# Resource Measurement
# ============================================================

def measure_resources(func, *args, sample_interval=0.005, **kwargs):
    """
    运行 func，并记录运行时间和进程的 RSS 内存峰值。

    返回:
        output: func 的返回值
        metrics: 时间及内存指标
    """
    process = psutil.Process(os.getpid())

    baseline_rss = process.memory_info().rss
    peak_rss = baseline_rss
    stop_event = threading.Event()

    def sample_memory():
        nonlocal peak_rss

        while not stop_event.wait(sample_interval):
            current_rss = process.memory_info().rss
            peak_rss = max(peak_rss, current_rss)

    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()

    start = time.perf_counter()

    try:
        output = func(*args, **kwargs)
    finally:
        elapsed = time.perf_counter() - start

        stop_event.set()
        monitor.join()

        # 再取一次样，包含函数刚结束时仍占用的内存
        peak_rss = max(peak_rss, process.memory_info().rss)

    mib = 1024 ** 2

    metrics = {
        "time_seconds": float(elapsed),
        "baseline_rss_mib": float(baseline_rss / mib),
        "peak_rss_mib": float(peak_rss / mib),
        "additional_peak_rss_mib": float(
            (peak_rss - baseline_rss) / mib
        ),
    }

    return output, metrics


def estimate_exact_krr_cost(n_train, n_test, n_features):
    n = n_train
    t = n_test
    d = n_features
    # Train
    train_norm_flops = 2 * n * (2 * d - 1)

    # X_train @ X_train.T
    train_dot_flops = n * n * (2 * d - 1)

    # gamma
    train_other_kernel_flops = 4 * n * n

    # np.linalg.solve: LU decomposition
    train_solve_flops = (2 / 3) * n**3 + 2 * n**2

    estimated_training_flops = (
        train_norm_flops
        + train_dot_flops
        + train_other_kernel_flops
        + train_solve_flops
    )

    # Inference: rbf_kernel(X_test, X_train)
    test_norm_flops = (t + n) * (2 * d - 1)
    test_dot_flops = t * n * (2 * d - 1)
    test_other_kernel_flops = 4 * t * n

    # K_test_train @ alpha
    test_matvec_flops = t * (2 * n - 1)

    estimated_inference_flops = (
        test_norm_flops
        + test_dot_flops
        + test_other_kernel_flops
        + test_matvec_flops
    )

    mib = 1024 ** 2

    return {
        "estimated_training_flops": float(
            estimated_training_flops
        ),
        "estimated_inference_flops": float(
            estimated_inference_flops
        ),
        "training_rbf_exp_calls": int(n * n),
        "inference_rbf_exp_calls": int(t * n),

        #Actual Matrix size
        "one_training_kernel_matrix_mib": float(
            8 * n * n / mib
        ),
        "training_kernel_and_A_copy_mib": float(
            16 * n * n / mib
        ),
        "one_test_kernel_matrix_mib": float(
            8 * t * n / mib
        ),
    }


# ============================================================
# Cross-Validation
# ============================================================

def cross_validation(X, y, gamma, lambda_term):
    kf = KFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    train_losses = []
    val_losses = []

    for train_idx, val_idx in kf.split(X):

        X_train_fold = X[train_idx]
        X_val_fold = X[val_idx]
        y_train_fold = y[train_idx]
        y_val_fold = y[val_idx]

        model = ExactKRR(
            gamma=gamma,
            lambda_term=lambda_term
        )

        # Train on current fold
        model.fit(X_train_fold, y_train_fold)

        # Training RMSE
        y_train_pred = model.predict(X_train_fold)
        train_losses.append(
            rmse(y_train_fold, y_train_pred)
        )

        # Validation RMSE
        y_val_pred = model.predict(X_val_fold)
        val_losses.append(
            rmse(y_val_fold, y_val_pred)
        )

    return {
        "mean_cv_train_loss": float(
            np.mean(train_losses)
        ),
        "std_cv_train_loss": float(
            np.std(train_losses)
        ),
        "mean_cv_val_loss": float(
            np.mean(val_losses)
        ),
        "std_cv_val_loss": float(
            np.std(val_losses)
        ),
        "fold_train_losses": train_losses,
        "fold_val_losses": val_losses
    }


# ============================================================
# Run Experiment
# ============================================================

def run_experiment(
    X_train, X_test, y_train, y_test,
    gamma, lambda_term
):

    # Cross-validation
    cv_results = cross_validation(
        X_train,
        y_train,
        gamma=gamma,
        lambda_term=lambda_term
    )

    # Train final model on full training set
    model = ExactKRR(
        gamma=gamma,
        lambda_term=lambda_term
    )

    _, training_resources = measure_resources(
        model.fit,
        X_train,
        y_train
    )
    training_time = training_resources["time_seconds"]

    # Final training loss: 保持原来的计算方式
    y_train_pred = model.predict(X_train)
    train_loss = rmse(y_train, y_train_pred)

    # Final test loss and inference resources
    y_test_pred, inference_resources = measure_resources(
        model.predict,
        X_test
    )
    inference_time = inference_resources["time_seconds"]

    test_loss = rmse(y_test, y_test_pred)

    # FLOPs and matrix-memory estimates
    cost_estimate = estimate_exact_krr_cost(
        n_train=len(X_train),
        n_test=len(X_test),
        n_features=X_train.shape[1]
    )

    # Experiment results
    result = {
        "dataset": DATASET,
        "model": "ExactKRR",

        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": X_train.shape[1],

        "gamma": gamma,
        "lambda": lambda_term,

        "n_folds": N_FOLDS,
        "seed": SEED,

        "cross_validation": cv_results,

        "final_train_loss": train_loss,
        "final_test_loss": test_loss,

        # 原有时间字段
        "training_time": training_time,
        "inference_time": inference_time,

        # 新增资源字段
        "training_resources": training_resources,
        "inference_resources": inference_resources,
        "cost_estimate": cost_estimate
    }

    # Save JSON
    filename = f"{gamma:g}*{lambda_term:g}.json"
    save_path = RESULTS_DIR / filename

    with open(save_path, "w") as f:
        json.dump(result, f, indent=4)

    return result

# Main
def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset once
    X_train, X_test, y_train, y_test = (
        loader.load_auto_mpg(
            random_state=SEED
        )
    )

    all_results = []

    print(
        "\nGamma | Lambda | CV Train RMSE | "
        "CV Val RMSE | Test RMSE"
    )
    print("-" * 75)

    # Grid search
    for gamma in GAMMA_LIST:

        for lambda_term in LAMBDA_LIST:

            result = run_experiment(
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                gamma=gamma,
                lambda_term=lambda_term
            )

            all_results.append(result)

            cv = result["cross_validation"]

            print(
                f"{gamma:<8g} | "
                f"{lambda_term:<8g} | "
                f"{cv['mean_cv_train_loss']:<13.6f} | "
                f"{cv['mean_cv_val_loss']:<11.6f} | "
                f"{result['final_test_loss']:.6f}"
            )

    # Select best hyperparameters based on CV validation RMSE
    best = min(
        all_results,
        key=lambda r: r[
            "cross_validation"
        ]["mean_cv_val_loss"]
    )

    print("\n========================================")
    print("Best Hyperparameters")
    print("========================================")

    print(f"Gamma: {best['gamma']}")
    print(f"Lambda: {best['lambda']}")
    print(
        f"CV Train RMSE: "
        f"{best['cross_validation']['mean_cv_train_loss']:.6f}"
    )
    print(
        f"CV Validation RMSE: "
        f"{best['cross_validation']['mean_cv_val_loss']:.6f}"
    )
    print(
        f"Final Train RMSE: "
        f"{best['final_train_loss']:.6f}"
    )
    print(
        f"Final Test RMSE: "
        f"{best['final_test_loss']:.6f}"
    )

    print("\nFinal-model resource usage")
    print(
        f"Training time: "
        f"{best['training_time']:.3f} s"
    )
    print(
        f"Training peak RSS: "
        f"{best['training_resources']['peak_rss_mib']:.1f} MiB"
    )
    print(
        f"Additional peak RSS during training: "
        f"{best['training_resources']['additional_peak_rss_mib']:.1f} MiB"
    )
    print(
        f"Estimated training FLOPs: "
        f"{best['cost_estimate']['estimated_training_flops']:.3e}"
    )
    print(
        f"Inference time: "
        f"{best['inference_time']:.3f} s"
    )
    print(
        f"Inference peak RSS: "
        f"{best['inference_resources']['peak_rss_mib']:.1f} MiB"
    )

    print("\nAll experiments completed!")


if __name__ == "__main__":
    main()