import numpy as np
import pytest
from src import metrics

import numpy as np
import pytest
from src import metrics

def test_euclidean_distance():
    x = np.array([0, 0])
    y = np.array([3, 4])
    d = metrics.euclidean_distance(x, y)
    assert pytest.approx(d, 0.001) == 5.0

def test_hamming_distance():
    x = np.array([1, 0, 1, 1])
    y = np.array([1, 1, 0, 1])
    d = metrics.hamming_distance(x, y)
    assert d == 2

def test_manhattan_distance():
    x = np.array([1, 2, 3])
    y = np.array([4, 0, 3])
    d = metrics.manhattan_distance(x, y)
    assert d == 5

def test_jaccard_distance():
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([3, 4, 5, 6, 7])
    d = metrics.jaccard_distance(x, y)
    assert pytest.approx(d, 0.001) == 0.571

def test_cosine_distance():
    x = np.array([1, 0])
    y = np.array([0, 1])
    d = metrics.cosine_distance(x, y)
    assert pytest.approx(d, 0.001) == 1.0
