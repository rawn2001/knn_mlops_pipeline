"""Module pour envoyer les métriques MLflow vers Elasticsearch."""

from elasticsearch import Elasticsearch, helpers
from datetime import datetime
import mlflow
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Connexion à Elasticsearch
ES_HOST = "http://localhost:9200"
es_client = Elasticsearch(ES_HOST, request_timeout=30)

def check_elasticsearch_connection():
    """Vérifie la connexion à Elasticsearch."""
    try:
        if es_client.ping():
            logger.info("✅ Connexion à Elasticsearch établie")
            return True
    except Exception as e:
        logger.error(f"❌ Échec de connexion : {e}")
    return False

def create_index_patterns():
    """Crée les index dans Elasticsearch si ils n'existent pas."""
    indices = ["mlflow-metrics", "mlflow-runs"]
    for index in indices:
        if not es_client.indices.exists(index=index):
            es_client.indices.create(index=index, body={
                "mappings": {
                    "properties": {
                        "@timestamp": {"type": "date"},
                        "metric_value": {"type": "float"},
                        "metric_name": {"type": "keyword"},
                        "run_id": {"type": "keyword"},
                        "experiment_name": {"type": "keyword"},
                        "params": {"type": "object"},
                        "metrics": {"type": "object"},
                        "tags": {"type": "object"}
                    }
                }
            })
            logger.info(f"✅ Index '{index}' créé")

def send_metric_to_elasticsearch(run_id: str, metric_name: str, metric_value: float, 
                                  step: int = None, tags: dict = None):
    """Envoie une métrique vers Elasticsearch."""
    if not check_elasticsearch_connection():
        return False
    
    # Créer les index si nécessaire
    create_index_patterns()
    
    document = {
        "_index": "mlflow-metrics",
        "_source": {
            "@timestamp": datetime.utcnow().isoformat(),
            "run_id": run_id,
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "step": step,
            "experiment_name": mlflow.active_run().info.experiment_name if mlflow.active_run() else "default",
            "tags": tags or {}
        }
    }
    
    try:
        helpers.bulk(es_client, [document])
        logger.info(f"📊 Métrique '{metric_name}={metric_value}' envoyée")
        return True
    except Exception as e:
        logger.error(f"❌ Échec d'envoi de la métrique : {e}")
        return False

def send_run_summary(run_id: str, params: dict, metrics: dict, artifacts: list = None):
    """Envoie un résumé complet du run vers Elasticsearch."""
    if not check_elasticsearch_connection():
        return False
    
    # Créer les index si nécessaire
    create_index_patterns()
    
    document = {
        "_index": "mlflow-runs",
        "_source": {
            "@timestamp": datetime.utcnow().isoformat(),
            "run_id": run_id,
            "experiment_name": mlflow.active_run().info.experiment_name if mlflow.active_run() else "default",
            "status": mlflow.active_run().info.status if mlflow.active_run() else "unknown",
            "params": {k: str(v) for k, v in params.items()} if params else {},
            "metrics": {k: float(v) for k, v in metrics.items()} if metrics else {},
            "artifacts": artifacts or [],
            "tags": {}
        }
    }
    
    try:
        helpers.bulk(es_client, [document])
        logger.info(f"📦 Résumé du run '{run_id}' envoyé")
        return True
    except Exception as e:
        logger.error(f"❌ Échec d'envoi du résumé : {e}")
        return False
