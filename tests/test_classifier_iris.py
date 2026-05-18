import pytest
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score

from src.classifier import NearestNeighborClassifier
from src.dataset import train_test_split
from src.metrics import (
    euclidean_distance,
    hamming_distance,
    manhattan_distance,
    jaccard_distance,
    cosine_distance,
)

def do_test_classifier_accuracy_on_iris(metric_func):
    data = load_iris()
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42
    )

    clf = NearestNeighborClassifier(metric=metric_func)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    assert acc >= 0.6

def test_classifier_accuracy_on_iris():
    METRICS = [euclidean_distance, hamming_distance, manhattan_distance, jaccard_distance, cosine_distance]
    for metric in METRICS:
        do_test_classifier_accuracy_on_iris(metric)
