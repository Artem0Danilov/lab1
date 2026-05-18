import numpy as np
from src.dataset import train_test_split

def test_train_test_split_ratio():
    X = np.random.rand(100, 4)
    y = np.arange(100)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

    assert len(X_test) == 10
    assert len(X_train) == 90

def test_train_test_split_reproducibility():
    X = np.random.rand(50, 3)
    y = np.arange(50)

    split1 = train_test_split(X, y, test_size=0.2, random_state=123)
    split2 = train_test_split(X, y, test_size=0.2, random_state=123)

    for a, b in zip(split1, split2):
        assert np.array_equal(a, b)

def test_train_test_split_different_random_state():
    X = np.random.rand(50, 3)
    y = np.arange(50)

    split1 = train_test_split(X, y, test_size=0.2, random_state=1)
    split2 = train_test_split(X, y, test_size=0.2, random_state=2)

    assert not np.array_equal(split1[0], split2[0])

def test_train_test_split_alignment():
    X = np.array([[i, i + 1] for i in range(20)])
    y = np.arange(20)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    for x_val, y_val in zip(X_train, y_train):
        assert x_val[0] == y_val

    for x_val, y_val in zip(X_test, y_test):
        assert x_val[0] == y_val
