#!/usr/bin/env python3
"""
API REST pour exposition du modèle KNN via FastAPI.
Endpoints:
  - GET  /          → Page d'accueil avec documentation
  - POST /predict   → Prédiction sur nouvelles données
  - POST /retrain   → (Bonus) Réentraînement du modèle
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field, validator
from typing import List, Optional
import joblib
import numpy as np
import os
import logging

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialisation de l'application FastAPI
app = FastAPI(
    title="KNN Iris API",
    description="API de prédiction pour la classification Iris avec KNN",
    version="1.0.0"
)

# Chemins des modèles (configurables via variables d'environnement)
MODEL_PATH = os.getenv("MODEL_PATH", "knn_iris_model.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.pkl")

# Chargement global du modèle au démarrage (optimisation performance)
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    logger.info(f"✅ Modèle chargé depuis {MODEL_PATH}")
    logger.info(f"✅ Scaler chargé depuis {SCALER_PATH}")
except FileNotFoundError as e:
    logger.error(f"❌ Erreur de chargement : {e}")
    model = None
    scaler = None

# 📦 Schéma de données d'entrée (validation Pydantic)
class PredictionRequest(BaseModel):
    """Schéma pour une requête de prédiction"""
    sepal_length: float = Field(..., gt=0, lt=10, description="Longueur du sépale (cm)")
    sepal_width: float = Field(..., gt=0, lt=10, description="Largeur du sépale (cm)")
    petal_length: float = Field(..., gt=0, lt=10, description="Longueur du pétale (cm)")
    petal_width: float = Field(..., gt=0, lt=10, description="Largeur du pétale (cm)")
    
    @validator("*")
    def check_not_nan(cls, v):
        if np.isnan(v):
            raise ValueError("Les valeurs ne peuvent pas être NaN")
        return v

class PredictionResponse(BaseModel):
    """Schéma pour la réponse de prédiction"""
    prediction: str
    probabilities: Optional[dict] = None
    input_features: dict
    model_version: str = "1.0.0"

class RetrainRequest(BaseModel):
    """Schéma pour le réentraînement (Bonus)"""
    n_neighbors: Optional[int] = Field(None, ge=1, le=50, description="Nombre de voisins")
    retrain_with_all_data: Optional[bool] = Field(False, description="Utiliser tout le dataset")

# 🏠 Route d'accueil
@app.get("/", tags=["General"])
async def root():
    """Page d'accueil de l'API"""
    return {
        "message": "Bienvenue sur l'API KNN Iris 🌸",
        "docs": "/docs",
        "endpoints": {
            "predict": "POST /predict",
            "health": "GET /health",
            "retrain": "POST /retrain (bonus)"
        }
    }

# ❤️ Route de santé (health check)
@app.get("/health", tags=["General"])
async def health_check():
    """Vérifie que l'API et le modèle sont opérationnels"""
    status = "ok" if model is not None else "error"
    return {
        "status": status,
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }

# 🔮 Route principale : Prédiction
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Effectue une prédiction sur de nouvelles données Iris.
    
    - **sepal_length**: Longueur du sépale en cm
    - **sepal_width**: Largeur du sépale en cm
    - **petal_length**: Longueur du pétale en cm
    - **petal_width**: Largeur du pétale en cm
    
    Retourne la classe prédite et les probabilités (si disponibles).
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé. Vérifiez les fichiers .pkl")
    
    try:
        # 1. Préparer les features sous forme de tableau numpy
        features = np.array([[
            request.sepal_length,
            request.sepal_width,
            request.petal_length,
            request.petal_width
        ]])
        
        # 2. Normaliser avec le scaler sauvegardé (CRUCIAL pour KNN)
        features_scaled = scaler.transform(features)
        
        # 3. Prédire
        prediction = model.predict(features_scaled)[0]
        
        # 4. (Optionnel) Probabilités par classe
        probabilities = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features_scaled)[0]
            classes = model.classes_
            probabilities = {cls: float(prob) for cls, prob in zip(classes, probs)}
        
        # 5. Retourner la réponse structurée
        return PredictionResponse(
            prediction=prediction,
            probabilities=probabilities,
            input_features=request.dict()
        )
        
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction : {e}")
        raise HTTPException(status_code=500, detail=f"Erreur interne : {str(e)}")

# 🔄 Route Bonus : Réentraînement (Excellence)
@app.post("/retrain", tags=["Training"], status_code=202)
async def retrain(request: RetrainRequest, background_tasks: BackgroundTasks):
    """
    (Bonus) Lance un réentraînement asynchrone du modèle.
    
    ⚠️ En production, utiliser une queue de tâches (Celery, RQ).
    Ici, on simule avec BackgroundTasks de FastAPI.
    """
    def _retrain_task(n_neighbors: Optional[int], use_all: bool):
        try:
            from model_pipeline import prepare_data, train_model, save_model
            
            # Charger les données
            X_train, X_test, y_train, y_test, _ = prepare_data("iris.csv")
            
            # Paramètres de réentraînement
            param_grid = {"n_neighbors": [n_neighbors]} if n_neighbors else None
            
            # Entraîner
            new_model, best_params, best_score = train_model(
                X_train, y_train, param_grid=param_grid
            )
            
            # Sauvegarder (écrase l'ancien)
            save_model(new_model, MODEL_PATH)
            logger.info(f"✅ Modèle réentraîné : k={best_params.get('n_neighbors')}, score={best_score:.3f}")
            
        except Exception as e:
            logger.error(f"❌ Échec du réentraînement : {e}")
    
    # Lancer en tâche de fond
    background_tasks.add_task(
        _retrain_task,
        n_neighbors=request.n_neighbors,
        use_all=request.retrain_with_all_data
    )
    
    return {
        "message": "Réentraînement lancé en arrière-plan",
        "status": "accepted",
        "note": "Vérifiez les logs pour le résultat"
    }

# 📚 Documentation automatique (Swagger UI) accessible sur /docs
# FastAPI la génère automatiquement grâce aux docstrings et Pydantic
