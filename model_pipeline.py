"""
Pipeline modulaire KNN - Iris dataset avec suivi MLflow
"""

import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib
matplotlib.use("Agg")  # Mode non-interactif pour CI/WSL
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from typing import Tuple, Dict, Any, Optional
from mlflow_to_elasticsearch import send_metric_to_elasticsearch, send_run_summary, check_elasticsearch_connection, create_index_patterns
from mlflow_to_elasticsearch import send_metric_to_elasticsearch, send_run_summary, check_elasticsearch_connection

# Configuration MLflow (expérimentation)
mlflow.set_experiment("KNN_Iris_Experiment")

def prepare_data(data_source: str, test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Charge, prétraite et divise les données."""
    cols = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
    df = pd.read_csv(data_source, header=None, names=cols)
    X = df.iloc[:, :-1].values
    y = df["species"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_model(X_train: np.ndarray, y_train: np.ndarray, 
                param_grid: Dict[str, list] = None, cv: int = 5,
                run_name: Optional[str] = None) -> Tuple[KNeighborsClassifier, Dict[str, Any], float]:
    """Entraîne un KNN avec GridSearchCV et logue dans MLflow."""
    if param_grid is None:
        param_grid = {"n_neighbors": list(range(1, 21))}
    
    # Démarrer un run MLflow
    with mlflow.start_run(run_name=run_name):
        # Logger les paramètres de l'expérience
        mlflow.log_param("cv_folds", cv)
        mlflow.log_param("param_grid", str(param_grid))
        mlflow.log_param("training_samples", len(X_train))
        
        # GridSearchCV
        grid = GridSearchCV(
            KNeighborsClassifier(), param_grid, cv=cv, scoring="accuracy", n_jobs=-1
        )
        grid.fit(X_train, y_train)
        
        best_knn = grid.best_estimator_
        best_params = grid.best_params_
        best_score = grid.best_score_
        
        # Logger les meilleurs hyperparamètres et score CV
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("cv_best_score", best_score)
        
        # Logger le modèle avec MLflow (format natif)
        mlflow.sklearn.log_model(
            best_knn, 
            artifact_path="model",
            registered_model_name="knn_iris_model"  # Optionnel: registre de modèles
        )
        
        print(f"✅ Meilleur k : {best_params.get('n_neighbors')} | Score CV : {best_score:.3f}")
        print(f"📊 Run MLflow ID : {mlflow.active_run().info.run_id}")
        
        return best_knn, best_params, best_score

def evaluate_model(model: KNeighborsClassifier, X_test: np.ndarray, y_test: np.ndarray,
                   run_id: Optional[str] = None) -> Tuple[np.ndarray, float]:
    """Évalue le modèle et logue les métriques dans MLflow."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    # Si un run est actif, logger les métriques de test
    if mlflow.active_run() or run_id:
        if not mlflow.active_run() and run_id:
            mlflow.start_run(run_id=run_id)
        
        mlflow.log_metric("test_accuracy", acc)
        
        # Logger la matrice de confusion comme artefact
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
        plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.title("Matrice de Confusion")
        plt.tight_layout()
        
        # Sauvegarder et logger l'image
        plt.savefig("confusion_matrix.png")
        mlflow.log_artifact("confusion_matrix.png")
        plt.close()
        
        # Logger le classification report comme fichier texte
        report = classification_report(y_test, y_pred, output_dict=True)
        joblib.dump(report, "classification_report.pkl")
        mlflow.log_artifact("classification_report.pkl")
    
    # Affichage console
    print(f"\n📊 Accuracy test : {acc*100:.2f}%")
    print("\n📋 Classification Report :")
    print(classification_report(y_test, y_pred))
    
    return y_pred, acc

def save_model(model: KNeighborsClassifier, filepath: str = "knn_iris_model.pkl") -> None:
    """Sauvegarde le modèle entraîné (format joblib classique)."""
    joblib.dump(model, filepath)
    print(f"\n💾 Modèle sauvegardé dans : '{filepath}'")

def load_model(filepath: str = "knn_iris_model.pkl") -> KNeighborsClassifier:
    """Charge un modèle sauvegardé."""
    model = joblib.load(filepath)
    print(f"📥 Modèle chargé depuis : '{filepath}'")
    return model

def log_to_elasticsearch(run_id: str, params: dict, metrics: dict, artifacts: list = None):
    """Envoie les métriques d'un run vers Elasticsearch."""
    if check_elasticsearch_connection():
        create_index_patterns()
        # Envoyer chaque métrique individuellement (pour les graphiques temporels)
        for name, value in metrics.items():
            send_metric_to_elasticsearch(run_id, name, value)
        # Envoyer le résumé complet du run
        send_run_summary(run_id, params, metrics, artifacts)
