# SURROGATE LOSSES and CLASSIFICATION

This project presents an empirical study of supervised learning through **Empirical Risk Minimization (ERM)**, focusing on how the choice of convex surrogate loss functions affects classification performance. The study is inspired by the foundational paper *Convexity, Classification, and Risk Bounds* (Bartlett et al., 2006).

Since directly minimizing the 0-1 loss is computationally intractable (NP-hard), this project implements and analyzes various convex surrogates to evaluate their optimization behavior and consistency with the true classification error.

## Objectives
*   Train linear predictors using **Hinge loss** (SVM), **Logistic loss**, and **Squared loss**
*   Compare optimization dynamics between **Batch Gradient Descent** and the stochastic **Pegasos** algorithm.
*   Evaluate model robustness and generalization across linearly separable, non-separable (label noise), and real-world datasets.

## Project Structure

The project is divided into core implementation logic (`src/`) and analysis notebooks for experimentation and testing.

### Core Implementation (`src/`)
*   **`losses.py`**: Contains the vectorized implementations for `HingeLoss`, `LogisticLoss`, and `SquaredLoss`. Each class provides methods to compute the surrogate loss value and its gradient with respect to the weights.
*   **`linear_classifier.py`**: Implements the `LinearClassifier` class. It manages the model weights and includes two optimization solvers: a standard **Batch** solver and the stochastic **Pegasos** solver with a decaying learning rate.
*   **`data_utils.py`**: Provides tools for data preparation, including feature scaling, bias term addition, and synthetic data generation for both separable and noisy environments.

### Analysis and Testing
*   **`01_dataset_check.ipynb`**: A verification notebook used to visualize the geometry of the synthetic datasets and confirm proper label formatting.
*   **`02_loss_check.ipynb`**: Performs unit tests on the vectorized loss implementations to ensure that loss values and gradients match theoretical expectations
*   **`03_classifier_check.ipynb`**: The main experimental notebook. It performs the empirical comparison between different losses, visualizes decision boundaries, and analyzes the impact of L2 regularization on weight divergence.



## Getting Started
To reproduce the analysis, the main entry point is the `03_classifier_check.ipynb` notebook, which utilizes the modules in the `src/` directory to train the models and generate results.