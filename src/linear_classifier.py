import numpy as np
from src.losses import BaseLoss

class LinearClassifier:
    def __init__(self, loss_function: BaseLoss, lambda_reg: float = 0.01, 
                 solver: str = 'batch', epochs: int = 100, eta0: float = 0.1):
        """
        loss_function: Instance of a class derived from BaseLoss
        lambda_reg: L2 regularization parameter (lambda).
        solver: 'batch' (Standard Gradient Descent) or 'pegasos' (Stochastic GD).
        epochs: Number of full passes over the dataset.
        eta0: Initial learning rate.
        """
        self.loss_function = loss_function
        self.lambda_reg = lambda_reg
        self.solver = solver
        self.epochs = epochs
        self.eta0 = eta0
        self.w = None
        
        # Logging arrays for plotting
        self.loss_history = []
        self.train_error_history = []
        self.test_error_history = []

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray = None, y_test: np.ndarray = None):
        '''Trains the linear classifier using the specified solver and logs performance metrics.'''
        n_samples, n_features = X_train.shape

        self.w = np.zeros(n_features)

        t = 1 #step counter used for Pegasos learning rate decay
        
        for epoch in range(self.epochs):
            
            if self.solver == 'batch':
                # Calculate gradient over the entire dataset X_train
                y_pred = X_train @ self.w
                grad_loss = self.loss_function.compute_gradient(y_train, y_pred, X_train)
                
                # L2 Regularization gradient
                grad_reg = self.lambda_reg * self.w
                
                # Do not regularize w[0] (the bias term)
                grad_reg[0] = 0.0 
                
                # Update weights
                self.w -= self.eta0 * (grad_loss + grad_reg)
                
            elif self.solver == 'pegasos':
                # Calculate gradient one sample at a time
                indices = np.random.permutation(n_samples) # Shuffle data to prevent cycles
                for i in indices:
                    X_i = X_train[i:i+1]
                    y_i = y_train[i:i+1]
                    y_pred_i = X_i @ self.w
                    
                    # Decreasing learning rate
                    eta_t = 1.0 / (self.lambda_reg * t) if self.lambda_reg > 0 else self.eta0
                    
                    grad_loss = self.loss_function.compute_gradient(y_i, y_pred_i, X_i)
                    grad_reg = self.lambda_reg * self.w
                    
                    grad_reg[0] = 0.0
                    
                    self.w -= eta_t * (grad_loss + grad_reg)
                    t += 1
                        
            # Recalculate predictions for the whole dataset to log performance
            y_pred_full = X_train @ self.w
            
            # Optimization metric (Surrogate Loss + L2 Penalty)
            base_loss = self.loss_function.compute_loss(y_train, y_pred_full)
            reg_loss = 0.5 * self.lambda_reg * np.sum(self.w[1:]**2)
            self.loss_history.append(base_loss + reg_loss)
            
            # Evaluation metric (0-1 Loss / Classification Error)
            train_err = np.mean(np.sign(y_pred_full) != y_train)
            self.train_error_history.append(train_err)
            
            # Log test error if test data is provided
            if X_test is not None and y_test is not None:
                test_err = np.mean(np.sign(X_test @ self.w) != y_test)
                self.test_error_history.append(test_err)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns the final class predictions in {-1, 1}"""
        return np.sign(X @ self.w)