
import pandas as pd
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"

NUMERICAL_FEATURES = [
    "Age", "Fare", "SibSp", "Parch", "Pclass"
]

CATEGORICAL_FEATURES = ["Sex", "Embarked"]


# 1. Load data
def load_data():
    df = pd.read_csv(DATA_PATH)

    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df["Survived"]

    return X, y


# 2. Numerical preprocessing
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])


# 3. Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 4. Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_pipeline, NUMERICAL_FEATURES),
    ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
])


# 5. Create model pipeline
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])


# 6. Split data
def split_data(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


# 7. Train model
def train_model(model_pipeline, X_train, y_train):
    model_pipeline.fit(X_train, y_train)
    return model_pipeline


# 8. Make predictions
def predict(model_pipeline, X_test):
    return model_pipeline.predict(X_test)


# 9. Evaluate model
def evaluate_model(y_test, y_pred):

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    return metrics


# 10. Main function
def main():

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    
    mlflow.set_experiment("Titanic_Survival_Prediction_Docker")

    with mlflow.start_run():

        # Log general parameters
        mlflow.log_param(
            "model_type", "RandomForestClassifier"
        )

        mlflow.log_param("random_state", 42)
        mlflow.log_param("test_size", 0.2)

        # Train model
        model = train_model(
            model_pipeline,
            X_train,
            y_train
        )

        # Log classifier hyperparameters
        classifier_params = model.named_steps[
            "classifier"
        ].get_params()

        mlflow.log_params(classifier_params)

        # Make predictions
        y_pred = predict(model, X_test)

        # Evaluate model
        metrics = evaluate_model(y_test, y_pred)

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log trained model (MLflow 2.x compatible)
        mlflow.sklearn.log_model(
         model,
         name="titanic_model",
         serialization_format="cloudpickle",
)

        print("\nModel logged successfully to MLflow!")

    return metrics


if __name__ == "__main__":
    metrics = main()
