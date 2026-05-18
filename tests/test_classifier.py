import numpy as np
from src.classifier import NearestNeighborClassifier
from src.metrics import euclidean_distance

def test_classifier_predict_single_point():
    X_train = np.array([[0,0],[5,5],[10,10]])
    y_train = np.array([0,1,2])

    clf = NearestNeighborClassifier(metric=euclidean_distance)
    clf.fit(X_train, y_train)

    X_test = np.array([[6,6]])
    y_pred = clf.predict(X_test)

    assert y_pred[0] == 1
