from pathlib import Path

import loader
from models.RFF import RFF
from utils import run_experiment

# DATASET = "Auto MPG_flops"
# GAMMA_LIST = [0.01]
# LAMBDA_LIST = [0.001]

# DATASET = "Wine Quality_best"
# GAMMA_LIST = [0.01]
# LAMBDA_LIST = [0.01]

DATASET = "California Housing_best"
GAMMA_LIST = [0.1]
LAMBDA_LIST = [0.01]

N_COMPONENTS_LIST = [10, 50, 100, 500, 1000, 5000]
N_FOLDS = 5
SEED = 42
RESULTS_DIR = Path("RFF_Results") / DATASET


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = loader.load_california_housing(random_state=SEED)
    all_results = []
    print("\nGamma | Lambda | Components | CV Train RMSE | CV Val RMSE | Test RMSE")
    print("-" * 90)

    for gamma in GAMMA_LIST:
        for lambda_term in LAMBDA_LIST:
            for n_components in N_COMPONENTS_LIST:
                result = run_experiment(
                    X_train, X_test, y_train, y_test,
                    dataset=DATASET, model_name="RFF",
                    model_factory=lambda gamma=gamma, lambda_term=lambda_term,
                        n_components=n_components: RFF(
                            gamma=gamma, lambda_term=lambda_term,
                            n_components=n_components, random_state=SEED),
                    gamma=gamma, lambda_term=lambda_term,
                    n_components=n_components, results_dir=RESULTS_DIR,
                    n_folds=N_FOLDS, seed=SEED,
                )
                all_results.append(result)
                cv = result["cross_validation"]
                print(f"{gamma:<8g} | {lambda_term:<8g} | {n_components:<10d} | "
                      f"{cv['mean_cv_train_loss']:<13.6f} | "
                      f"{cv['mean_cv_val_loss']:<11.6f} | "
                      f"{result['final_test_loss']:.6f}")

    best = min(all_results, key=lambda r: r["cross_validation"]["mean_cv_val_loss"])
    print("\nBest RFF Hyperparameters")
    print(f"Gamma: {best['gamma']}; Lambda: {best['lambda']}; "
          f"Number of components: {best['n_components']}")
    print(f"CV Train RMSE: {best['cross_validation']['mean_cv_train_loss']:.6f}")
    print(f"CV Validation RMSE: {best['cross_validation']['mean_cv_val_loss']:.6f}")
    print(f"Final Train RMSE: {best['final_train_loss']:.6f}")
    print(f"Final Test RMSE: {best['final_test_loss']:.6f}")
    print(f"Training time: {best['training_time']:.3f} s")
    print(f"Training peak RSS: {best['training_resources']['peak_rss_mib']:.1f} MiB")
    print(f"Inference time: {best['inference_time']:.3f} s")
    print("\nAll experiments completed!")


if __name__ == "__main__":
    main()
