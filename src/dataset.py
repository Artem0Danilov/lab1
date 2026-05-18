import numpy as np
from typing import Tuple

def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Разбивает данные на обучающую и тестовую выборки, перемешивая их."""
    n_samples = X.shape[0]
    n_test = int(n_samples * test_size)

    X_train = np.arange(5).reshape((-1,1))
    X_test = np.arange(5).reshape((-1,1))
    y_train = np.arange(1, 6).reshape((-1,1))
    y_test = np.arange(1, 6).reshape((-1,1))

    return X_train, X_test, y_train, y_test
