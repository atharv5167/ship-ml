
import pytest

from sklearn.base import clone

from src.train import (
    load_data,
    split_data,
    model_pipeline,
    train_model,
    predict,
    evaluate_model
)


@pytest.fixture
def dataset():
    X, y = load_data()
    return X, y


@pytest.fixture
def split_dataset(dataset):
    X, y = dataset

    X_train, X_test, y_train, y_test = split_data(X, y)

    return X_train, X_test, y_train, y_test


# Train model only once
@pytest.fixture
def trained_model(split_dataset):

    X_train, X_test, y_train, y_test = split_dataset

    model = clone(model_pipeline)

    model = train_model(model, X_train, y_train)

    return model


# Test 1: Data loading
def test_data_loads(dataset):

    X, y = dataset

    assert len(X) == len(y)
    assert X.shape[1] == 7
    assert set(y.unique()).issubset({0, 1})


# Test 2: Train-test split
def test_split_works(dataset, split_dataset):

    X, y = dataset

    X_train, X_test, y_train, y_test = split_dataset

    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) + len(y_test) == len(y)

    assert len(y_test) == len(X_test)

    assert abs(len(X_test) / len(X) - 0.2) < 0.01


# Test 3: Predictions are valid
def test_predictions_are_valid(split_dataset, trained_model):

    X_train, X_test, y_train, y_test = split_dataset

    y_pred = predict(trained_model, X_test)

    assert len(y_pred) == len(y_test)
    assert set(y_pred).issubset({0, 1})


# Test 4: Model accuracy threshold
def test_accuracy_threshold(split_dataset, trained_model):

    X_train, X_test, y_train, y_test = split_dataset

    y_pred = predict(trained_model, X_test)

    metrics = evaluate_model(y_test, y_pred)

    assert metrics["accuracy"] > 0.70
