import os
import joblib
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")  # Empêche plt.show() de bloquer en CI/terminal

from model_pipeline import prepare_data, train_model, evaluate_model, save_model, load_model

@pytest.fixture
def data_fixture():
    X_train, X_test, y_train, y_test, scaler = prepare_data("iris.csv")
    return X_train, X_test, y_train, y_test, scaler

def test_prepare_data(data_fixture):
    X_train, X_test, y_train, y_test, _ = data_fixture
    assert X_train.shape[0] > 0 and X_test.shape[0] > 0
    assert X_train.shape[1] == 4
    assert len(np.unique(y_train)) == 3

def test_train_model(data_fixture):
    X_train, _, y_train, _, _ = data_fixture
    model, params, score = train_model(X_train, y_train)
    assert score > 0.90
    assert "n_neighbors" in params

def test_evaluate_model(data_fixture):
    X_train, X_test, y_train, y_test, _ = data_fixture
    model, _, _ = train_model(X_train, y_train)
    y_pred, acc = evaluate_model(model, X_test, y_test)
    assert acc > 0.80
    assert len(y_pred) == len(y_test)

def test_save_load_model():
    X_train, _, y_train, _, _ = prepare_data("iris.csv")
    model, _, _ = train_model(X_train, y_train)
    
    save_model(model, "tmp_test_model.pkl")
    loaded = load_model("tmp_test_model.pkl")
    
    assert loaded is not None
    os.remove("tmp_test_model.pkl")  # Nettoyage
