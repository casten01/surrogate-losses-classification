import numpy as np
from abc import ABC, abstractmethod

class BaseLoss(ABC):

    @abstractmethod
    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute the loss given true labels and predicted scores."""
        pass

    @abstractmethod
    def compute_gradient(self, y_true: np.ndarray, y_pred: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Compute the gradient of the loss with respect to predicted scores."""
        pass

class HingeLoss(BaseLoss):
    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # [1 - y*f(x)]_+(1)
        margins = y_true * y_pred
        return float(np.mean(np.maximum(0, 1 - margins)))

    def compute_gradient(self, y_true: np.ndarray, y_pred: np.ndarray, X: np.ndarray) -> np.ndarray:
        margins = y_true * y_pred
        mask = (margins < 1).astype(float)
        # If margin < 1, gradient = -y*x, otherwise 0
        gradients = -y_true[:, np.newaxis] * X * mask[:, np.newaxis]
        return gradients.mean(axis=0)
    
class LogisticLoss(BaseLoss):
    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        margins = y_true * y_pred
        stable_ln = np.logaddexp(0, -margins)
        return float(np.mean(stable_ln))

    def compute_gradient(self, y_true: np.ndarray, y_pred: np.ndarray, X: np.ndarray) -> np.ndarray:
        margins = y_true * y_pred
        # sigma(-y*w*x) = 1 / (1 + exp(y*w*x)) with clip for stability
        sigma_minus = 1 / (1 + np.exp(np.clip(margins, -250, 250)))
        gradients = -y_true[:, np.newaxis] * X * sigma_minus[:, np.newaxis]
        return gradients.mean(axis=0)

class SquaredLoss(BaseLoss):
    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        margins = y_true * y_pred
        return float(np.mean((1 - margins)**2))

    def compute_gradient(self, y_true: np.ndarray, y_pred: np.ndarray, X: np.ndarray) -> np.ndarray:
        margins = y_true * y_pred
        gradients = -2 * y_true[:, np.newaxis] * X * (1 - margins)[:, np.newaxis]
        return gradients.mean(axis=0)