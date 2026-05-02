#!/usr/bin/env python3
"""Point d'entrée orchestré via CLI avec suivi MLflow + Elasticsearch."""

import argparse
import sys
import joblib
import mlflow
from model_pipeline import prepare_data, train_model, evaluate_model, save_model, log_to_elasticsearch

def run_pipeline(args):
    stage = args.stage
    print(f"\n{'=' * 50}\n🚀 STAGE EXÉCUTÉ : {stage.upper()}\n{'=' * 50}")
    
    # Configuration MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("KNN_Iris_Experiment")
    
    try:
        if stage in ["prepare", "all"]:
            print("📦 1/4 Préparation des données...")
            X_train, X_test, y_train, y_test, scaler = prepare_data(
                args.data_path, args.test_size
            )
            joblib.dump(scaler, "scaler.pkl")
            joblib.dump((X_train, X_test, y_train, y_test), "data_splits.pkl")
            print("✅ Données préparées & split sauvegardé.")
            if stage == "prepare": return

        if stage in ["train", "all"]:
            print("\n🤖 2/4 Entraînement avec MLflow...")
            X_train, X_test, y_train, y_test = joblib.load("data_splits.pkl")
            
            # Lancer l'entraînement avec logging
            model, best_params, best_score = train_model(
                X_train, y_train, run_name=f"run_{args.model_path}"
            )
            save_model(model, args.model_path)
            
            # 🎯 Envoyer les métriques vers Elasticsearch
            run_id = mlflow.active_run().info.run_id if mlflow.active_run() else None
            if run_id:
                log_to_elasticsearch(
                    run_id=run_id,
                    params=best_params,
                    metrics={"cv_best_score": best_score},
                    artifacts=["model"]
                )
            
            print("✅ Modèle entraîné & sauvegardé.")
            if stage == "train": return

        if stage in ["evaluate", "all"]:
            print("\n📈 3/4 Évaluation...")
            model = joblib.load(args.model_path)
            X_train, X_test, y_train, y_test = joblib.load("data_splits.pkl")
            y_pred, acc = evaluate_model(model, X_test, y_test)
            
            # 🎯 Logger l'accuracy de test vers Elasticsearch
            run_id = mlflow.active_run().info.run_id if mlflow.active_run() else None
            if run_id:
                from mlflow_to_elasticsearch import send_metric_to_elasticsearch
                send_metric_to_elasticsearch(run_id, "test_accuracy", acc)
            
            print("✅ Évaluation terminée.")

        print(f"\n🎉 STAGE '{stage}' TERMINÉ AVEC SUCCÈS.")
        print("🔍 MLflow UI : http://localhost:5000")
        print("🔍 Kibana : http://localhost:5601")
        
    except Exception as e:
        print(f"\n❌ ERREUR CRITIQUE : {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline KNN Iris avec monitoring")
    parser.add_argument("--stage", type=str, default="all", 
                        choices=["prepare", "train", "evaluate", "all"],
                        help="Étape à exécuter")
    parser.add_argument("--data-path", type=str, default="iris.csv", help="Chemin CSV")
    parser.add_argument("--test-size", type=float, default=0.2, help="Taille test set")
    parser.add_argument("--model-path", type=str, default="knn_iris_model.pkl", help="Chemin modèle")
    run_pipeline(parser.parse_args())
