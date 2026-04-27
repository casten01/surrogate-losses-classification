import numpy as np
from sklearn.datasets import load_breast_cancer, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def format_and_scale(X_train, X_test, y_train, y_test):
    """Internal utility to standardize features, add bias, and convert labels to {-1, 1}."""
    y_train_conv = np.where(y_train <= 0, -1, 1)
    y_test_conv = np.where(y_test <= 0, -1, 1)
    
    #Fit only on training data to prevent data leakage, then transform both train and test
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_bias = np.c_[np.ones(X_train_scaled.shape[0]), X_train_scaled]
    X_test_bias = np.c_[np.ones(X_test_scaled.shape[0]), X_test_scaled]
    
    return X_train_bias, X_test_bias, y_train_conv, y_test_conv

def get_real_dataset():
    """
    Loads the Breast Cancer dataset, formats it, and returns the train/test split.
    Features: 30 continuous numerical. Samples: 569.
    """
    # Load the data
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return format_and_scale(X_train, X_test, y_train, y_test)

def get_synthetic_separable(n_samples=500):
    """
    Generates 2 well-separated 2D clusters (linearly separable).
    Returns: X_train, X_test, y_train, y_test formatted.
    """
    X, y = make_blobs(n_samples=n_samples, centers=[[-3, -3], [3, 3]], cluster_std=1.0, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return format_and_scale(X_train, X_test, y_train, y_test)

def get_synthetic_non_separable(n_samples=500):
    """
    Generates 2 overlapping 2D clusters (not linearly separable).
    Returns: X_train, X_test, y_train, y_test formatted.
    """
    X, y = make_blobs(n_samples=n_samples, centers=[[-0.5, -0.5], [0.5, 0.5]], cluster_std=1.5, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return format_and_scale(X_train, X_test, y_train, y_test)