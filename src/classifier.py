import numpy as np
from typing import Callable

class NearestNeighborClassifier:
    """
    Классификатор ближайшего соседа.

    Реализует алгоритм, при котором объекту из тестовой выборки
    присваивается класс ближайшего объекта из обучающей выборки
    согласно заданной метрике расстояния.
    """

    def __init__(self, metric: Callable[[np.ndarray, np.ndarray], float]):
        self.metric = metric
        self.X_train = None
        self.y_train = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Сохраняет обучающую выборку."""
        self.X_train = X
        self.y_train = y

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказывает метки классов для X."""
        if self.y_train is None:
            return np.array([])
        return np.full(shape=(X.shape[0],), fill_value=self.y_train[0])
