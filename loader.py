import numpy as np
import pandas as pd


from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy.spatial.distance import pdist
from sklearn.datasets import fetch_california_housing


def compute_median_distance(X_train, sample_size=1000, seed=42):
    """
    Compute median pairwise Euclidean distance
    from a random subset of training samples.
    """
    X_train = np.asarray(X_train, dtype=np.float64)

    rng = np.random.default_rng(seed)

    n = X_train.shape[0]
    m = min(sample_size, n)

    indices = rng.choice(n, size=m, replace=False)
    X_sample = X_train[indices]

    # Pairwise Euclidean distances
    distances = pdist(X_sample, metric="euclidean")

    # Exclude zero distances
    distances = distances[distances > 0]

    if len(distances) == 0:
        raise ValueError("No positive pairwise distances found.")

    return float(np.median(distances))


def load_auto_mpg(test_size=0.2, random_state=42):
    """
    Load UCI Auto MPG Dataset (ID=9).

    Target: mpg

    Returns
    -------
    X_train : ndarray
    X_test  : ndarray
    y_train : ndarray
    y_test  : ndarray
    """

    # Fetch dataset
    auto_mpg = fetch_ucirepo(id=9)

    # Extract features and target
    X = auto_mpg.data.features.copy()
    y = auto_mpg.data.targets.to_numpy(dtype=np.float64).ravel()

    # Drop car name (categorical text)
    X = X.drop(columns=["car_name", "car name"], errors="ignore")

    # Convert features to numeric
    X = X.replace("?", np.nan)
    X = X.apply(pd.to_numeric, errors="coerce")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # Handle missing values
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # Standardize features
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Auto MPG Dataset loaded.")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples:     {len(X_test)}")
    print(f"Features:         {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test

def load_wine_quality(test_size=0.2, random_state=42):
    """
    Load UCI Wine Quality Dataset (ID=186).

    Returns
    -------
    X_train : ndarray
    X_test  : ndarray
    y_train : ndarray
    y_test  : ndarray
    """

    # Fetch dataset
    wine_quality = fetch_ucirepo(id=186)

    # Extract features and target
    X = wine_quality.data.features.to_numpy(dtype=np.float64)
    y = wine_quality.data.targets.to_numpy(dtype=np.float64).ravel()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # Standardize features
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Wine Quality Dataset loaded.")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples:     {len(X_test)}")
    print(f"Features:         {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test

def load_california_housing(test_size=0.2, random_state=42):
    """
    Load California Housing Dataset.
    
    Returns
    -------
    X_train : ndarray
    X_test  : ndarray
    y_train : ndarray
    y_test  : ndarray
    """

    # Fetch dataset
    california_housing = fetch_california_housing()

    # Extract features and target
    X = california_housing.data
    y = california_housing.target

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # Standardize features
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("California Housing Dataset loaded.")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples:     {len(X_test)}")
    print(f"Features:         {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test


def load_online_news_popularity(
    test_size=0.2,
    sample_size=30_000,
    random_state=42
):
    """
    Load the UCI Online News Popularity dataset (ID=332).

    Target: shares

    Returns
    -------
    X_train : ndarray
    X_test  : ndarray
    y_train : ndarray
    y_test  : ndarray
    """

    # Fetch dataset
    news = fetch_ucirepo(id=332)

    # Extract features and target
    X = news.data.features.copy()
    y = news.data.targets.iloc[:, 0].copy()

    # Drop non-predictive columns if present
    X = X.drop(columns=["url", "timedelta"], errors="ignore")

    # Convert features and target to numeric
    X = X.replace("?", np.nan)
    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    # Keep feature and target rows aligned; remove rows with missing target
    data = X.copy()
    data["shares"] = y
    data = data.dropna(subset=["shares"])

    # Randomly sample rows
    if sample_size is not None:
        if sample_size > len(data):
            raise ValueError(
                f"sample_size={sample_size} exceeds dataset size ({len(data)})."
            )
        data = data.sample(n=sample_size, random_state=random_state)

    X = data.drop(columns=["shares"])
    y = data["shares"].to_numpy(dtype=np.float64)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # Handle missing feature values
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Online News Popularity Dataset loaded.")
    print(f"Samples used:     {len(data)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples:     {len(X_test)}")
    print(f"Features:         {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test